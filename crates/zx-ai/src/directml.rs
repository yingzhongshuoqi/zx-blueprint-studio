//! 跨 N卡 / A卡 / Intel 核显 ONNX Runtime + DirectML 动态加载推理封装。
//!
//! 采用 `ort` `load-dynamic` + `api-19` 兼容模式：当 `onnxruntime.dll` 不存在或设备不支持
//! DirectML 时优雅安全降级（绝不崩溃），自动交由纯 Rust 视觉管线无缝兜底。

use anyhow::{anyhow, bail, Result};
use image::{imageops::FilterType, GrayImage, Luma, RgbaImage};
use ort::environment::Environment;
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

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
}

static ORT_ENV: OnceLock<Result<(Arc<Environment>, String), String>> = OnceLock::new();

fn find_dll_in_search_paths(dll_name: &str) -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(dll_name);
            if p.is_file() {
                return Some(p);
            }
            let sub = dir.join("runtime").join(dll_name);
            if sub.is_file() {
                return Some(sub);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join(dll_name);
        if p.is_file() {
            return Some(p);
        }
        let sub = cwd.join("runtime").join(dll_name);
        if sub.is_file() {
            return Some(sub);
        }
    }
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(dll_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn ensure_ort_env() -> Result<(Arc<Environment>, String)> {
    let res = ORT_ENV.get_or_init(|| {
        let Some(dll_path) = find_dll_in_search_paths("onnxruntime.dll") else {
            return Err("未检测到 onnxruntime.dll，已自动使用纯 Rust 原生算法运行".to_string());
        };
        let builder = ort::init_from(&dll_path)
            .map_err(|e| format!("动态加载 onnxruntime.dll 失败: {e}"))?;
        let env = builder
            .with_name("zx-blueprint-studio")
            .build()
            .map_err(|e| format!("初始化 ONNX Runtime 环境失败: {e}"))?;
        Ok((Arc::new(env), dll_path.to_string_lossy().into_owned()))
    });
    match res {
        Ok((env, p)) => Ok((env.clone(), p.clone())),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

/// 探测本机 `onnxruntime.dll` 与 `DirectML.dll` 可用状态（绝不崩溃）。
pub fn probe_directml_status() -> DirectMlStatus {
    let ort_path = find_dll_in_search_paths("onnxruntime.dll");
    let dml_found = find_dll_in_search_paths("DirectML.dll").is_some()
        || Path::new(r"C:\Windows\System32\DirectML.dll").is_file();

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
        Ok((_, path_str)) => DirectMlStatus {
            ort_dll_found: true,
            ort_dll_path: Some(path_str),
            directml_dll_found: dml_found,
            runtime_ready: true,
            provider_label: if dml_found {
                "DirectML GPU (DX12 跨显卡)".into()
            } else {
                "ONNX Runtime CPU".into()
            },
            note: if dml_found {
                "ONNX Runtime + DirectML 已就绪，下载模型后即开启跨显卡加速。".into()
            } else {
                "ONNX Runtime CPU 已就绪（未检测到 DirectML.dll）。".into()
            },
        },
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

fn build_session(model_path: &Path) -> Result<Session> {
    let (env, _) = ensure_ort_env()?;
    if !model_path.is_file() {
        bail!("ONNX 模型文件不存在: {}", model_path.display());
    }
    let mut builder = Session::builder(&env)
        .map_err(|e| anyhow!("创建 ONNX Session Builder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置优化等级失败: {e}"))?;

    // 优先注册 DirectML（支持 NVIDIA / AMD / Intel 核显），自动附带 CPU 回退
    builder = match builder.with_execution_providers([
        ep::DirectML::default().build(),
        ep::CPU::default().build(),
    ]) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!("注册 DirectML EP 失败，将回退 CPU 推理: {e}");
            Session::builder(&env)
                .map_err(|e2| anyhow!("重建 Session Builder 失败: {e2}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e2| anyhow!("设置优化等级失败: {e2}"))?
        }
    };

    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("加载 ONNX 模型失败 ({}): {e}", model_path.display()))?;
    Ok(session)
}

/// 使用本地 ONNX 抠图模型（ISNet-Anime / BiRefNet / U2NetP）推理精确前景 Alpha 掩码。
pub fn run_matting_onnx(img: &RgbaImage, model_path: &Path) -> Result<GrayImage> {
    let mut session = build_session(model_path)?;
    let (orig_w, orig_h) = img.dimensions();

    let fname = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let in_size: usize = if fname.contains("birefnet") || fname.contains("isnet") {
        1024
    } else {
        512
    };

    let resized = image::imageops::resize(img, in_size as u32, in_size as u32, FilterType::Triangle);
    let plane = in_size * in_size;
    let mut buf = vec![0.0f32; 3 * plane];
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..in_size {
        for x in 0..in_size {
            let p = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * in_size + x;
            for c in 0..3 {
                buf[c * plane + idx] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }

    let tensor = Tensor::from_array(([1usize, 3, in_size, in_size], buf))
        .map_err(|e| anyhow!("构造抠图输入张量失败: {e}"))?;
    let input_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());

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
    let need_sigmoid = min_v < -0.1 || max_v > 1.1;

    let mut mask_small = GrayImage::new(ow as u32, oh as u32);
    let denom = (max_v - min_v).max(1e-6);
    for y in 0..oh {
        for x in 0..ow {
            let v = slice[y * ow + x];
            let prob = if need_sigmoid {
                1.0 / (1.0 + (-v).exp())
            } else {
                ((v - min_v) / denom).clamp(0.0, 1.0)
            };
            mask_small.put_pixel(x as u32, y as u32, Luma([(prob * 255.0).round() as u8]));
        }
    }

    let full = image::imageops::resize(&mask_small, orig_w, orig_h, FilterType::Triangle);
    Ok(full)
}

/// 使用本地 HRNet 动漫五官关键点 ONNX 模型推理精准五官锚点。
pub fn run_face_landmarks_onnx(img: &RgbaImage, model_path: &Path) -> Result<FaceLandmarks> {
    let mut session = build_session(model_path)?;
    let (orig_w, orig_h) = img.dimensions();
    let in_size = 256usize;

    let resized = image::imageops::resize(img, in_size as u32, in_size as u32, FilterType::Triangle);
    let plane = in_size * in_size;
    let mut buf = vec![0.0f32; 3 * plane];
    for y in 0..in_size {
        for x in 0..in_size {
            let p = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * in_size + x;
            buf[idx] = p[0] as f32 / 255.0;
            buf[plane + idx] = p[1] as f32 / 255.0;
            buf[2 * plane + idx] = p[2] as f32 / 255.0;
        }
    }

    let tensor = Tensor::from_array(([1usize, 3, in_size, in_size], buf))
        .map_err(|e| anyhow!("构造五官输入张量失败: {e}"))?;
    let input_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());

    let outputs = session
        .run(ort::inputs![input_name.as_str() => tensor])
        .map_err(|e| anyhow!("ONNX 五官推理失败: {e}"))?;
    let (_, first_out) = outputs
        .iter()
        .next()
        .ok_or_else(|| anyhow!("五官模型无输出张量"))?;
    let (shape, data) = first_out
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("提取五官输出张量失败: {e}"))?;

    let mut pts: Vec<(f32, f32, f32)> = Vec::new();
    if shape.len() == 4 {
        let k = shape[1] as usize;
        let hm_h = shape[2] as usize;
        let hm_w = shape[3] as usize;
        for c in 0..k {
            let base = c * hm_h * hm_w;
            let mut best_val = f32::MIN;
            let mut best_idx = 0usize;
            for i in 0..(hm_h * hm_w) {
                let v = data[base + i];
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            let py = (best_idx / hm_w) as f32 / hm_h.max(1) as f32 * orig_h as f32;
            let px = (best_idx % hm_w) as f32 / hm_w.max(1) as f32 * orig_w as f32;
            pts.push((px, py, best_val));
        }
    } else if shape.len() == 3 && shape[2] >= 2 {
        let k = shape[1] as usize;
        let stride = shape[2] as usize;
        for c in 0..k {
            let px = data[c * stride] * orig_w as f32;
            let py = data[c * stride + 1] * orig_h as f32;
            let conf = if stride >= 3 { data[c * stride + 2] } else { 0.85 };
            pts.push((px, py, conf));
        }
    } else {
        bail!("未识别的五官输出维度: {:?}", shape);
    }

    if pts.len() < 5 {
        bail!("五官关键点数量不足: {}", pts.len());
    }

    let avg_pt = |indices: &[usize]| -> LandmarkPoint {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut cnt = 0usize;
        for &i in indices {
            if let Some(&(x, y, _)) = pts.get(i) {
                sx += x;
                sy += y;
                cnt += 1;
            }
        }
        let d = cnt.max(1) as f32;
        LandmarkPoint { x: sx / d, y: sy / d }
    };

    let (left_eye, right_eye, nose, mouth_left, mouth_center, mouth_right, left_brow, right_brow) =
        if pts.len() >= 28 {
            (
                avg_pt(&[11, 12, 13, 14, 15, 16]),
                avg_pt(&[17, 18, 19, 20, 21, 22]),
                avg_pt(&[23]),
                avg_pt(&[24]),
                avg_pt(&[25, 27]),
                avg_pt(&[26]),
                (5..=7).map(|i| LandmarkPoint { x: pts[i].0, y: pts[i].1 }).collect(),
                (8..=10).map(|i| LandmarkPoint { x: pts[i].0, y: pts[i].1 }).collect(),
            )
        } else {
            (
                LandmarkPoint { x: pts[0].0, y: pts[0].1 },
                LandmarkPoint { x: pts[1].0, y: pts[1].1 },
                LandmarkPoint { x: pts[2].0, y: pts[2].1 },
                LandmarkPoint { x: pts[3].0, y: pts[3].1 },
                LandmarkPoint {
                    x: 0.5 * (pts[3].0 + pts[4].0),
                    y: 0.5 * (pts[3].1 + pts[4].1),
                },
                LandmarkPoint { x: pts[4].0, y: pts[4].1 },
                Vec::new(),
                Vec::new(),
            )
        };

    let min_x = pts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
    let min_y = pts.iter().map(|p| p.1).fold(f32::MAX, f32::min);
    let max_x = pts.iter().map(|p| p.0).fold(f32::MIN, f32::max);
    let max_y = pts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
    let avg_conf = pts.iter().map(|p| p.2).sum::<f32>() / (pts.len() as f32);

    Ok(FaceLandmarks {
        face_box: [
            (min_x - 12.0).max(0.0),
            (min_y - 16.0).max(0.0),
            (max_x + 12.0).min(orig_w as f32),
            (max_y + 12.0).min(orig_h as f32),
        ],
        left_eye,
        right_eye,
        nose,
        mouth_left,
        mouth_center,
        mouth_right,
        left_brow,
        right_brow,
        confidence: avg_conf.clamp(0.0, 1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_does_not_panic() {
        let st = probe_directml_status();
        assert!(!st.provider_label.is_empty());
    }
}

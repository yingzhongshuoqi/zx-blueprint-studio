//! AI 扁平矢量底图重绘助手（3 套黄金中文提示词模板 + 零新增依赖轻量图生图 API 客户端）。
//!
//! 复用 workspace 既有 `reqwest` 与 `base64`，0 KB 包体膨胀；所有用户 API Key 仅存本地
//! `.gitignore` 忽略的 `user_config.json`，严禁写入源码或入库。

use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use image::{DynamicImage, ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::time::Duration;
use zx_core::{PALETTE_NAMES, PALETTE_RGB};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StylizePromptTemplate {
    pub id: String,
    pub title: String,
    pub badge: String,
    pub target_layers: String,
    pub description: String,
    pub prompt: String,
    pub palette_hint: String,
}

/// 返回内置的 3 套黄金中文扁平矢量图生图提示词模板（可直接复制至豆包/即梦/ChatGPT 或 API 直连调用）。
pub fn builtin_stylize_prompts() -> Vec<StylizePromptTemplate> {
    let palette_hint = zx_official_palette_constraint_text();
    vec![
        StylizePromptTemplate {
            id: "flat_vector_img2img".into(),
            title: "扁平矢量贴纸风 · 图生图专用".into(),
            badge: "默认推荐 · 通用角色".into(),
            target_layers: "约 120~200 层".into(),
            description: "保留角色发色、帽子与服饰核心识别度，去繁就简为圆润大色块 + 闭合粗描边 + 完整白色贴纸外边。".into(),
            prompt: "把这张图中的角色重绘为极简Q版扁平矢量贴纸风。保留角色的核心发色、帽子和服装特征，但将所有细节高度几何化简化：头发合并为圆润的大色块，去掉细碎发丝、复杂花纹和金属光影。采用纯色平涂，严格禁止任何颜色渐变、厚涂笔触和模糊阴影，暗部只用极少的硬边缘纯色块表现。全身使用粗细均匀、闭合清晰的深色粗描边，角色外围加一圈完整的白色粗贴纸描边。纯浅蓝色背景，可点缀少量星星、圆形等简单纯色几何装饰。".into(),
            palette_hint: palette_hint.clone(),
        },
        StylizePromptTemplate {
            id: "ultra_lean_chibi".into(),
            title: "极低层数萌系版 · ≤5主色".into(),
            badge: "极简爽图 · 超省层".into(),
            target_layers: "约 60~130 层".into(),
            description: "完全由大面积纯色几何块拼接，无阴影无渐变，主色克制在 5 色以内，特别适合双人合图或大头像。".into(),
            prompt: "极简日系Q版卡通头像，扁平矢量平涂风格，粗细一致的清晰粗线条。画面完全由大面积纯色色块拼接组成，无阴影、无渐变、无高光纹理。五官和发型极度简化为圆润的几何形状，整体配色克制统一（不超过 5 种主色），主体外围带一圈纯色粗描边。背景为极简浅蓝色块搭配少量圆形、星形等基础几何贴纸元素，干净利落，无任何文字。".into(),
            palette_hint: palette_hint.clone(),
        },
        StylizePromptTemplate {
            id: "diecut_badge".into(),
            title: "精致模切徽章版 · 双层彩白粗边".into(),
            badge: "卡比/徽章同款质感".into(),
            target_layers: "约 100~180 层".into(),
            description: "自带内白外彩双层模切粗边与明快纯色平涂，居中构图搭配几何云朵/爱心/星星，出图即印刷级徽章。".into(),
            prompt: "日系可爱Q版模切贴纸插画，扁平矢量设计，粗黑轮廓线清晰闭合，外围带有醒目的双层粗描边（内白外彩）。角色采用大色块纯色平涂，仅保留极简的硬边二分阴影，拒绝一切渐变、水彩、厚涂和写实反光。服装装饰与头发高度概括，线条圆润好概括。画面居中构图，背景为纯色几何色块与简约云朵、爱心、星星图形组合，整体像一套可直接印刷的卡通徽章贴纸，色彩明快统一。".into(),
            palette_hint,
        },
    ]
}

/// 生成《诛仙世界》官方 20 色纯色色卡约束提示语，引导生图模型输出高贴合度纯色。
pub fn zx_official_palette_constraint_text() -> String {
    let swatches: Vec<String> = (0..20)
        .map(|i| {
            let [r, g, b] = PALETTE_RGB[i];
            format!("{}#{:02X}{:02X}{:02X}", PALETTE_NAMES[i], r, g, b)
        })
        .collect();
    format!(
        "【配色约束】全图色块尽量严格贴合以下 20 种官方纯色色卡（纯色平涂、禁止复杂渐变与脏灰过渡）：{}。",
        swatches.join("、")
    )
}

/// 组合最终提示词（可选附带《诛仙世界》官方 20 色色卡约束）。
pub fn compose_prompt(base_prompt: &str, include_zx_palette: bool) -> String {
    let trimmed = base_prompt.trim();
    if !include_zx_palette {
        return trimmed.to_string();
    }
    if trimmed.is_empty() {
        zx_official_palette_constraint_text()
    } else {
        format!("{trimmed}\n\n{}", zx_official_palette_constraint_text())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Img2ImgProvider {
    OpenAiImages,
    GeminiImage,
    SiliconFlow,
    DoubaoArk,
    Custom,
}

impl Img2ImgProvider {
    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::OpenAiImages => "https://api.openai.com/v1",
            Self::GeminiImage => "https://generativelanguage.googleapis.com/v1beta",
            Self::SiliconFlow => "https://api.siliconflow.cn/v1",
            Self::DoubaoArk => "https://ark.cn-beijing.volces.com/api/v3",
            Self::Custom => "https://api.openai.com/v1",
        }
    }

    pub fn default_model(&self) -> &'static str {
        match self {
            Self::OpenAiImages => "gpt-image-1",
            Self::GeminiImage => "gemini-2.0-flash-exp-image-generation",
            Self::SiliconFlow => "black-forest-labs/FLUX.1-Kontext-dev",
            Self::DoubaoArk => "doubao-seededit-3-0-i2i-250628",
            Self::Custom => "gpt-image-1",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Img2ImgConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_img2img_provider")]
    pub provider: Img2ImgProvider,
    #[serde(default = "default_img2img_base_url")]
    pub base_url: String,
    #[serde(default = "default_img2img_model")]
    pub model: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_img2img_size")]
    pub size: String,
    #[serde(default = "default_img2img_strength")]
    pub strength: f32,
}

fn default_img2img_provider() -> Img2ImgProvider {
    Img2ImgProvider::OpenAiImages
}
fn default_img2img_base_url() -> String {
    Img2ImgProvider::OpenAiImages.default_base_url().to_string()
}
fn default_img2img_model() -> String {
    Img2ImgProvider::OpenAiImages.default_model().to_string()
}
fn default_img2img_size() -> String {
    "1024x1024".to_string()
}
fn default_img2img_strength() -> f32 {
    0.68
}

impl Default for Img2ImgConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: default_img2img_provider(),
            base_url: default_img2img_base_url(),
            model: default_img2img_model(),
            api_key: String::new(),
            size: default_img2img_size(),
            strength: default_img2img_strength(),
        }
    }
}

impl Img2ImgConfig {
    /// 返回脱敏副本，前端展示绝不回传明文 API Key。
    pub fn redacted(&self) -> Self {
        let mut c = self.clone();
        if !c.api_key.is_empty() {
            let prefix: String = c.api_key.chars().take(4).collect();
            c.api_key = format!("{prefix}****");
        }
        c
    }
}

fn encode_input_png(img: &RgbaImage, max_side: u32) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    let cur_max = w.max(h).max(1);
    let scaled = if cur_max > max_side {
        let r = max_side as f32 / cur_max as f32;
        image::imageops::resize(
            img,
            ((w as f32 * r).round() as u32).max(1),
            ((h as f32 * r).round() as u32).max(1),
            image::imageops::FilterType::Triangle,
        )
    } else {
        img.clone()
    };
    let mut buf = Vec::new();
    DynamicImage::ImageRgba8(scaled)
        .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .context("编码待重绘 PNG 图像失败")?;
    Ok(buf)
}

/// 零依赖纯 Rust 构造 RFC-7578 `multipart/form-data` 请求体（用于 OpenAI `/images/edits`）。
fn build_multipart_image_edit(
    boundary: &str,
    model: &str,
    prompt: &str,
    size: &str,
    png_bytes: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(png_bytes.len() + prompt.len() + 512);
    let push_field = |out: &mut Vec<u8>, name: &str, value: &str| {
        out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        out.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
                .as_bytes(),
        );
    };

    push_field(&mut body, "model", model);
    push_field(&mut body, "prompt", prompt);
    if !size.trim().is_empty() {
        push_field(&mut body, "size", size.trim());
    }
    push_field(&mut body, "response_format", "b64_json");

    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"image\"; filename=\"input.png\"\r\nContent-Type: image/png\r\n\r\n",
    );
    body.extend_from_slice(png_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn decode_base64_image(b64_raw: &str) -> Result<RgbaImage> {
    let cleaned = b64_raw
        .trim()
        .split_once(",")
        .map(|(_, rest)| rest)
        .unwrap_or(b64_raw.trim());
    let bytes = B64
        .decode(cleaned.replace(['\r', '\n', ' '], ""))
        .context("解码返回的 Base64 图像数据失败")?;
    let dyn_img = image::load_from_memory(&bytes).context("解析返回的图像字节流失败")?;
    Ok(dyn_img.to_rgba8())
}

/// 从常见各家图像生成/编辑 API JSON 响应中提取 Base64 图像或下载 URL。
pub(crate) fn extract_image_payload_from_json(val: &serde_json::Value) -> Option<(bool, String)> {
    // 1. OpenAI / Doubao / SiliconFlow 常见 base64 字段
    for ptr in [
        "/data/0/b64_json",
        "/images/0/b64_json",
        "/output/image_base64",
        "/image",
        "/b64_json",
    ] {
        if let Some(s) = val.pointer(ptr).and_then(|v| v.as_str()) {
            if s.len() > 64 && !s.starts_with("http://") && !s.starts_with("https://") {
                return Some((true, s.to_string()));
            }
        }
    }

    // 2. Gemini generateContent: candidates[0].content.parts[*].inlineData.data / inline_data.data
    if let Some(parts) = val
        .pointer("/candidates/0/content/parts")
        .and_then(|v| v.as_array())
    {
        for part in parts {
            if let Some(s) = part
                .pointer("/inlineData/data")
                .or_else(|| part.pointer("/inline_data/data"))
                .and_then(|v| v.as_str())
            {
                if s.len() > 64 {
                    return Some((true, s.to_string()));
                }
            }
        }
    }

    // 3. URL 返回回退（OpenAI / SiliconFlow / Doubao Ark）
    for ptr in [
        "/data/0/url",
        "/images/0/url",
        "/output/image_url",
        "/url",
        "/image",
    ] {
        if let Some(s) = val.pointer(ptr).and_then(|v| v.as_str()) {
            if s.starts_with("http://") || s.starts_with("https://") {
                return Some((false, s.to_string()));
            }
        }
    }

    None
}

async fn resolve_json_to_image(client: &reqwest::Client, text: &str) -> Result<RgbaImage> {
    let val: serde_json::Value =
        serde_json::from_str(text).context("解析图生图服务返回的 JSON 失败")?;
    let Some((is_b64, payload)) = extract_image_payload_from_json(&val) else {
        let preview: String = text.chars().take(280).collect();
        bail!("接口响应中未找到图像数据（b64_json/inlineData/url），原始片段: {preview}");
    };
    if is_b64 {
        decode_base64_image(&payload)
    } else {
        let resp = client
            .get(&payload)
            .send()
            .await
            .context("下载图生图返回的临时图片 URL 失败")?;
        if !resp.status().is_success() {
            bail!("下载重绘结果图失败: HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await.context("读取重绘结果图字节失败")?;
        let dyn_img = image::load_from_memory(&bytes).context("解析下载的重绘结果图失败")?;
        Ok(dyn_img.to_rgba8())
    }
}

/// 调用配置的图生图 API 将原图重绘为扁平矢量贴纸风格底图。
pub async fn stylize_image_via_api(
    img: &RgbaImage,
    cfg: &Img2ImgConfig,
    prompt: &str,
) -> Result<RgbaImage> {
    let base_url = cfg.base_url.trim().trim_end_matches('/');
    let model = cfg.model.trim();
    let api_key = cfg.api_key.trim();
    let prompt_clean = prompt.trim();

    if base_url.is_empty() || model.is_empty() {
        bail!("请先填写图生图 API 的 Base URL 与模型名称");
    }
    if api_key.is_empty() {
        bail!("请先填写图生图 API Key（仅保存在本机 user_config.json，绝不上传或入库）");
    }
    if prompt_clean.is_empty() {
        bail!("重绘提示词不能为空");
    }

    let png_bytes = encode_input_png(img, 1024)?;
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .user_agent(concat!("ZX-Blueprint-Studio/", env!("CARGO_PKG_VERSION")))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    match cfg.provider {
        Img2ImgProvider::OpenAiImages => {
            let endpoint = if base_url.ends_with("/images/edits") {
                base_url.to_string()
            } else {
                format!("{base_url}/images/edits")
            };
            let boundary = "----ZXBlueprintStudioBoundary7MA4YWxkTrZu0gW";
            let body = build_multipart_image_edit(boundary, model, prompt_clean, &cfg.size, &png_bytes);
            let resp = http
                .post(&endpoint)
                .bearer_auth(api_key)
                .header(
                    reqwest::header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(body)
                .send()
                .await
                .context("请求 OpenAI Images 图生图接口失败")?;
            let status = resp.status();
            let text = resp.text().await.context("读取 OpenAI Images 响应失败")?;
            if !status.is_success() {
                bail!(
                    "OpenAI 图生图接口返回错误 ({status}): {}",
                    text.chars().take(320).collect::<String>()
                );
            }
            resolve_json_to_image(&http, &text).await
        }

        Img2ImgProvider::GeminiImage => {
            let endpoint = if base_url.contains(":generateContent") {
                base_url.to_string()
            } else {
                format!("{base_url}/models/{model}:generateContent")
            };
            let b64_img = B64.encode(&png_bytes);
            let body = serde_json::json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "text": prompt_clean },
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": b64_img
                            }
                        }
                    ]
                }],
                "generationConfig": {
                    "responseModalities": ["IMAGE", "TEXT"]
                }
            });
            let resp = http
                .post(&endpoint)
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .context("请求 Gemini 图像重绘接口失败")?;
            let status = resp.status();
            let text = resp.text().await.context("读取 Gemini 图像响应失败")?;
            if !status.is_success() {
                bail!(
                    "Gemini 图像接口返回错误 ({status}): {}",
                    text.chars().take(320).collect::<String>()
                );
            }
            resolve_json_to_image(&http, &text).await
        }

        Img2ImgProvider::SiliconFlow | Img2ImgProvider::DoubaoArk | Img2ImgProvider::Custom => {
            let endpoint = if base_url.ends_with("/images/generations")
                || base_url.ends_with("/images/edits")
            {
                base_url.to_string()
            } else {
                format!("{base_url}/images/generations")
            };
            let data_uri = format!("data:image/png;base64,{}", B64.encode(&png_bytes));
            let body = match cfg.provider {
                Img2ImgProvider::SiliconFlow => serde_json::json!({
                    "model": model,
                    "prompt": prompt_clean,
                    "image": data_uri,
                    "image_size": if cfg.size.trim().is_empty() { "1024x1024" } else { cfg.size.trim() },
                    "batch_size": 1,
                    "num_inference_steps": 24,
                    "guidance_scale": 7.0,
                    "strength": cfg.strength.clamp(0.15, 0.98)
                }),
                Img2ImgProvider::DoubaoArk => serde_json::json!({
                    "model": model,
                    "prompt": prompt_clean,
                    "image": data_uri,
                    "size": if cfg.size.trim().is_empty() { "adaptive" } else { cfg.size.trim() },
                    "response_format": "b64_json",
                    "watermark": false
                }),
                _ => serde_json::json!({
                    "model": model,
                    "prompt": prompt_clean,
                    "image": data_uri,
                    "size": if cfg.size.trim().is_empty() { "1024x1024" } else { cfg.size.trim() },
                    "strength": cfg.strength.clamp(0.15, 0.98),
                    "response_format": "b64_json"
                }),
            };
            let resp = http
                .post(&endpoint)
                .bearer_auth(api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| anyhow!("请求图生图服务 ({endpoint}) 失败: {e}"))?;
            let status = resp.status();
            let text = resp.text().await.context("读取图生图响应失败")?;
            if !status.is_success() {
                bail!(
                    "图生图接口返回错误 ({status}): {}",
                    text.chars().take(320).collect::<String>()
                );
            }
            resolve_json_to_image(&http, &text).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_stylize_prompts_and_compose() {
        let prompts = builtin_stylize_prompts();
        assert_eq!(prompts.len(), 3);
        assert_eq!(prompts[0].id, "flat_vector_img2img");
        assert_eq!(prompts[1].id, "ultra_lean_chibi");
        assert_eq!(prompts[2].id, "diecut_badge");
        assert!(prompts[0].prompt.contains("极简Q版扁平矢量贴纸风"));
        assert!(prompts[1].prompt.contains("不超过 5 种主色"));
        assert!(prompts[2].prompt.contains("双层粗描边（内白外彩）"));

        let plain = compose_prompt(&prompts[0].prompt, false);
        assert_eq!(plain, prompts[0].prompt);
        let with_pal = compose_prompt(&prompts[0].prompt, true);
        assert!(with_pal.contains("象牙白#EEF7F2"));
        assert!(with_pal.contains("藏蓝#144A74"));
    }

    #[test]
    fn test_img2img_redaction_and_json_extraction() {
        let mut cfg = Img2ImgConfig::default();
        cfg.api_key = "sk-test-secret-9999".into();
        assert_eq!(cfg.redacted().api_key, "sk-t****");

        let fake_b64 = "A".repeat(80);
        let gemini_json = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{ "inlineData": { "mimeType": "image/png", "data": fake_b64 } }]
                }
            }]
        });
        let (is_b64, data) = extract_image_payload_from_json(&gemini_json).unwrap();
        assert!(is_b64);
        assert_eq!(data.len(), 80);

        let url_json = serde_json::json!({
            "data": [{ "url": "https://example.com/out.png" }]
        });
        let (is_b64_2, url) = extract_image_payload_from_json(&url_json).unwrap();
        assert!(!is_b64_2);
        assert_eq!(url, "https://example.com/out.png");
    }
}

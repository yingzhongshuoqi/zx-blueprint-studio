//! OpenAI 兼容视觉大模型画师策划客户端（Gemini / Qwen-VL / DeepSeek / Ollama）。
//!
//! 所有用户 API Key 仅保存于本地 `.gitignore` 忽略的 `user_config.json`，严禁写入代码或入库！

use crate::img2img::Img2ImgConfig;
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use image::{DynamicImage, ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VlmProviderPreset {
    Gemini,
    QwenVl,
    DeepSeek,
    Ollama,
    Custom,
}

impl VlmProviderPreset {
    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
            Self::QwenVl => "https://dashscope.aliyuncs.com/compatible-mode/v1",
            Self::DeepSeek => "https://api.deepseek.com/v1",
            Self::Ollama => "http://127.0.0.1:11434/v1",
            Self::Custom => "https://api.openai.com/v1",
        }
    }

    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini-2.5-flash",
            Self::QwenVl => "qwen-vl-max",
            Self::DeepSeek => "deepseek-chat",
            Self::Ollama => "qwen2.5vl:7b",
            Self::Custom => "gpt-4o-mini",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmConfig {
    pub enabled: bool,
    pub provider: VlmProviderPreset,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: String,
}

impl Default for VlmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: VlmProviderPreset::QwenVl,
            base_url: VlmProviderPreset::QwenVl.default_base_url().into(),
            model: VlmProviderPreset::QwenVl.default_model().into(),
            api_key: String::new(),
        }
    }
}

impl VlmConfig {
    /// 返回脱敏副本（供前端安全展示，绝不回传明文 Key）。
    pub fn redacted(&self) -> Self {
        let mut c = self.clone();
        if !c.api_key.is_empty() {
            let prefix: String = c.api_key.chars().take(4).collect();
            c.api_key = format!("{prefix}****");
        }
        c
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserConfig {
    #[serde(default)]
    pub vlm: VlmConfig,
    #[serde(default)]
    pub img2img: Img2ImgConfig,
    #[serde(default = "default_mirror")]
    pub preferred_mirror: String,
    #[serde(default)]
    pub models_dir: String,
    #[serde(default)]
    pub game_blueprint_dir: String,
}

fn default_mirror() -> String {
    "auto".to_string()
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            vlm: VlmConfig::default(),
            img2img: Img2ImgConfig::default(),
            preferred_mirror: default_mirror(),
            models_dir: String::new(),
            game_blueprint_dir: String::new(),
        }
    }
}

pub fn load_user_config(path: &Path) -> UserConfig {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_user_config(path: &Path, cfg: &UserConfig) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let text = serde_json::to_string_pretty(cfg)?;
    fs::write(path, text)?;
    Ok(())
}

/// 视觉大模型输出的结构化画师策划单。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtisanPlan {
    pub style_category: String,
    pub subject_summary: String,
    /// `"auto" | "warm_crimson" | "cool_black" | "cel_blue" | "none"`
    pub lineart_mode: String,
    /// 推荐肤色樱粉罩层不透明度（`0..45`，经典动漫粉肌默认 `28`）
    pub skin_glaze_alpha: i32,
    /// `"lean" | "artisan" | "master"`
    pub recommended_preset: String,
    /// 11 套模板 ID 之一（如 `"transparent"`, `"polka_dots"`, `"polaroid"` 等）
    pub recommended_template: String,
    pub soft_gradient: bool,
    pub composition_advice: String,
    pub color_palette_notes: Vec<String>,
    pub focus_parts: Vec<String>,
    pub layer_budget_hint: usize,
}

impl Default for ArtisanPlan {
    fn default() -> Self {
        Self {
            style_category: "动漫立绘".into(),
            subject_summary: "二次元角色半身像".into(),
            lineart_mode: "auto".into(),
            skin_glaze_alpha: 28,
            recommended_preset: "artisan".into(),
            recommended_template: "transparent".into(),
            soft_gradient: false,
            composition_advice: "角色置于画布左侧，右侧预留 25% 避让主页 3D 立绘。".into(),
            color_palette_notes: vec!["肤色采用象牙白 + 28% 樱粉共享罩色层".into()],
            focus_parts: vec!["双眼高光".into(), "微笑嘴线".into(), "头饰与刘海".into()],
            layer_budget_hint: 240,
        }
    }
}

pub struct VlmPlannerClient {
    config: VlmConfig,
    http: reqwest::Client,
}

impl VlmPlannerClient {
    pub fn new(config: VlmConfig) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { config, http }
    }

    /// 分析输入图片并返回结构化 `ArtisanPlan`（严格走 OpenAI `/chat/completions` 兼容协议）。
    pub async fn plan_for_image(&self, img: &RgbaImage, user_hint: &str) -> Result<ArtisanPlan> {
        if self.config.base_url.trim().is_empty() || self.config.model.trim().is_empty() {
            bail!("请先在设置中填写视觉大模型 Base URL 与模型名称");
        }
        if self.config.provider != VlmProviderPreset::Ollama && self.config.api_key.trim().is_empty() {
            bail!("请先在设置中填写视觉大模型 API Key（仅保存在本机 user_config.json）");
        }

        // 将图片缩放到最长边 <= 768px 编码为 JPEG data URI，兼顾清晰度与低 Token 成本
        let (w, h) = img.dimensions();
        let max_side = w.max(h).max(1);
        let scaled = if max_side > 768 {
            let ratio = 768.0 / max_side as f32;
            image::imageops::resize(
                img,
                ((w as f32 * ratio).round() as u32).max(1),
                ((h as f32 * ratio).round() as u32).max(1),
                image::imageops::FilterType::Triangle,
            )
        } else {
            img.clone()
        };
        let mut jpeg_buf = Vec::new();
        DynamicImage::ImageRgba8(scaled)
            .to_rgb8()
            .write_to(&mut Cursor::new(&mut jpeg_buf), ImageFormat::Jpeg)
            .context("编码策划预览图失败")?;
        let data_uri = format!("data:image/jpeg;base64,{}", B64.encode(&jpeg_buf));

        let system_prompt = "你是《诛仙绘境》资深客单蓝图画师策划。游戏主页画布 1280×960，仅用 8 种几何贴纸与 20 色调色盘（<=400层，追求 180~280 层精致手绘感，严禁杂斑与星形画嘴）。请观察图片并严格只返回一个合法 JSON 对象，字段必须包含：style_category(string), subject_summary(string), lineart_mode(\"auto\"|\"warm_crimson\"|\"cool_black\"|\"cel_blue\"|\"none\"), skin_glaze_alpha(int 0..45), recommended_preset(\"lean\"|\"artisan\"|\"master\"), recommended_template(\"transparent\"|\"solid\"|\"polka_dots\"|\"diagonal_stripes\"|\"soft_grid\"|\"polaroid\"|\"comic_panels\"|\"chinese_round_window\"|\"folding_fan\"|\"magazine_frame\"|\"aura_glow\"), soft_gradient(bool), composition_advice(string), color_palette_notes(string[]), focus_parts(string[]), layer_budget_hint(int 100..380)。";

        let user_text = if user_hint.trim().is_empty() {
            "请分析这张图片，给出最适合《诛仙世界》个人主页贴纸蓝图的画师策划方案（只输出 JSON）。".to_string()
        } else {
            format!("用户补充需求：{user_hint}\n请结合图片给出画师策划方案（只输出 JSON）。")
        };

        let endpoint = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = serde_json::json!({
            "model": self.config.model,
            "temperature": 0.2,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": user_text },
                        { "type": "image_url", "image_url": { "url": data_uri } }
                    ]
                }
            ]
        });

        let mut req = self.http.post(&endpoint).json(&body);
        if !self.config.api_key.trim().is_empty() {
            req = req.bearer_auth(self.config.api_key.trim());
        }

        let resp = req.send().await.context("请求视觉大模型接口失败")?;
        let status = resp.status();
        let text = resp.text().await.context("读取视觉大模型响应失败")?;
        if !status.is_success() {
            bail!("视觉大模型返回错误 ({status}): {}", text.chars().take(300).collect::<String>());
        }

        let val: serde_json::Value =
            serde_json::from_str(&text).context("解析视觉大模型响应 JSON 失败")?;
        let content = val
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("视觉大模型响应缺少 choices[0].message.content"))?;

        parse_artisan_plan_json(content)
    }
}

pub fn parse_artisan_plan_json(raw: &str) -> Result<ArtisanPlan> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed)
        .trim();
    let stripped = stripped.strip_suffix("```").unwrap_or(stripped).trim();

    let json_slice = if let (Some(st), Some(en)) = (stripped.find('{'), stripped.rfind('}')) {
        &stripped[st..=en]
    } else {
        stripped
    };

    let mut plan: ArtisanPlan = serde_json::from_str(json_slice)
        .with_context(|| format!("解析 ArtisanPlan JSON 失败: {json_slice}"))?;
    plan.skin_glaze_alpha = plan.skin_glaze_alpha.clamp(0, 45);
    plan.layer_budget_hint = plan.layer_budget_hint.clamp(80, 380);
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_plan_with_fences() {
        let sample = "```json\n{\"style_category\":\"折纸插画\",\"subject_summary\":\"白发蓝衣少女\",\"lineart_mode\":\"cool_black\",\"skin_glaze_alpha\":28,\"recommended_preset\":\"artisan\",\"recommended_template\":\"transparent\",\"soft_gradient\":false,\"composition_advice\":\"左侧构图\",\"color_palette_notes\":[\"藏蓝+玫红\"],\"focus_parts\":[\"双眼\",\"皇冠\"],\"layer_budget_hint\":260}\n```";
        let plan = parse_artisan_plan_json(sample).unwrap();
        assert_eq!(plan.skin_glaze_alpha, 28);
        assert_eq!(plan.recommended_template, "transparent");
        assert_eq!(plan.layer_budget_hint, 260);
    }

    #[test]
    fn test_config_redaction() {
        let mut cfg = VlmConfig::default();
        cfg.api_key = "sk-secret-key-123456".into();
        let red = cfg.redacted();
        assert_eq!(red.api_key, "sk-s****");
    }
}

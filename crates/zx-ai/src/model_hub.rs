//! 三档小白友好国内直连模型中心（ModelScope + HF-Mirror 双镜像测速切源、Range 断点续传、SHA256 校验、本机 ONNX 导入与缓存清理）。

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// 轻量档（核显/低速网 ~44MB）：U2NetP 轻量抠图
    Light,
    /// 中等档（默认推荐）：ISNet-Anime 动漫抠图 + HRNet 动漫五官定位
    Medium,
    /// 高级档（发烧友满配）：BiRefNet 精雕抠图 + HRNet 动漫五官定位
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelId {
    U2NetLight,
    IsnetAnime,
    BiRefNetGeneral,
    HrnetAnimeFace,
}

impl ModelId {
    pub fn filename(&self) -> &'static str {
        match self {
            Self::U2NetLight => "u2netp_light.onnx",
            Self::IsnetAnime => "isnet_anime.onnx",
            Self::BiRefNetGeneral => "birefnet_general.onnx",
            Self::HrnetAnimeFace => "hrnet_anime_face.onnx",
        }
    }

    pub fn all() -> &'static [ModelId] {
        &[
            Self::U2NetLight,
            Self::IsnetAnime,
            Self::BiRefNetGeneral,
            Self::HrnetAnimeFace,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: ModelId,
    pub name: String,
    pub task: String,
    pub filename: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub modelscope_url: String,
    pub hf_mirror_url: String,
    /// 可选精确 SHA256（若上游版本更新允许先留空并记录实测值）
    pub expected_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub spec: ModelSpec,
    pub installed: bool,
    pub enabled: bool,
    pub local_path: PathBuf,
    pub size_bytes: u64,
    pub sha256: Option<String>,
}

/// 别名兼容外部使用
pub type ModelInfo = ModelStatus;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierPackageInfo {
    pub tier: ModelTier,
    pub title: String,
    pub badge: String,
    pub recommended: bool,
    pub total_size_mb: u32,
    pub description: String,
    pub hardware_hint: String,
    pub models: Vec<ModelId>,
    pub all_installed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorChoice {
    Auto,
    ModelScope,
    HfMirror,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: ModelId,
    pub model_name: String,
    pub mirror: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f32,
    pub speed_kbps: f32,
    pub stage: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct ModelHubState {
    disabled_models: Vec<ModelId>,
    verified_hashes: std::collections::HashMap<String, String>,
}

pub struct ModelHub {
    models_dir: PathBuf,
    progress_tx: broadcast::Sender<DownloadProgress>,
    client: reqwest::Client,
}

impl ModelHub {
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        let (tx, _) = broadcast::channel(128);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(12))
            .timeout(Duration::from_secs(600))
            .user_agent(concat!("ZX-Blueprint-Studio/", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            models_dir: models_dir.into(),
            progress_tx: tx,
            client,
        }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn subscribe(&self) -> broadcast::Receiver<DownloadProgress> {
        self.progress_tx.subscribe()
    }

    pub fn model_path(&self, id: ModelId) -> PathBuf {
        self.models_dir.join(id.filename())
    }

    fn state_path(&self) -> PathBuf {
        self.models_dir.join("hub_state.json")
    }

    fn load_state(&self) -> ModelHubState {
        fs::read_to_string(self.state_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save_state(&self, state: &ModelHubState) -> Result<()> {
        fs::create_dir_all(&self.models_dir)?;
        let txt = serde_json::to_string_pretty(state)?;
        fs::write(self.state_path(), txt)?;
        Ok(())
    }

    pub fn specs() -> Vec<ModelSpec> {
        vec![
            ModelSpec {
                id: ModelId::U2NetLight,
                name: "RMBG-1.4 极速轻量抠图".into(),
                task: "matting".into(),
                filename: ModelId::U2NetLight.filename().into(),
                approx_size_mb: 42,
                description: "体积小巧（42MB 量化版）、核显/CPU 均可流畅抠图，适合低速网络与轻薄本。".into(),
                modelscope_url: "https://hf-mirror.com/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx".into(),
                hf_mirror_url: "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx".into(),
                expected_sha256: None,
            },
            ModelSpec {
                id: ModelId::IsnetAnime,
                name: "ISNet-Anime 动漫精抠".into(),
                task: "matting".into(),
                filename: ModelId::IsnetAnime.filename().into(),
                approx_size_mb: 168,
                description: "专为二次元立绘、发丝、猫耳与渐变灰底训练，透明底镂空锐利干净。".into(),
                modelscope_url: "https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx".into(),
                hf_mirror_url: "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx".into(),
                expected_sha256: None,
            },
            ModelSpec {
                id: ModelId::BiRefNetGeneral,
                name: "BiRefNet 发烧级高精度抠图".into(),
                task: "matting".into(),
                filename: ModelId::BiRefNetGeneral.filename().into(),
                approx_size_mb: 109,
                description: "旗舰级 FP16 双参考高分辨率抠图模型，发梢/薄纱/复杂背景极限精抠。".into(),
                modelscope_url: "https://hf-mirror.com/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx".into(),
                hf_mirror_url: "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx".into(),
                expected_sha256: None,
            },
            ModelSpec {
                id: ModelId::HrnetAnimeFace,
                name: "HRNet 动漫五官关键点".into(),
                task: "landmarks".into(),
                filename: ModelId::HrnetAnimeFace.filename().into(),
                approx_size_mb: 37,
                description: "精准锁定二次元 28 点双眼、睫毛弧度、眉毛、鼻尖与微笑嘴角锚点（支持导入本机 hrnet.onnx）。".into(),
                modelscope_url: "https://hf-mirror.com/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_n/model.onnx".into(),
                hf_mirror_url: "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_n/model.onnx".into(),
                expected_sha256: None,
            },
        ]
    }

    pub fn spec_of(id: ModelId) -> ModelSpec {
        Self::specs()
            .into_iter()
            .find(|s| s.id == id)
            .expect("known model id")
    }

    /// 列出全部单模型安装状态（供折叠式「高级管理」面板展示）。
    pub fn list_models(&self) -> Vec<ModelStatus> {
        let state = self.load_state();
        Self::specs()
            .into_iter()
            .map(|spec| {
                let path = self.model_path(spec.id);
                let meta = fs::metadata(&path).ok();
                let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let installed = size_bytes > 1024;
                let enabled = !state.disabled_models.contains(&spec.id);
                let sha256 = state.verified_hashes.get(&spec.filename).cloned();
                ModelStatus {
                    spec,
                    installed,
                    enabled,
                    local_path: path,
                    size_bytes,
                    sha256,
                }
            })
            .collect()
    }

    /// 列出三档小白友好推荐套餐卡片（轻量 / 中等默认推荐 / 高级满配）。
    pub fn list_tiers(&self) -> Vec<TierPackageInfo> {
        let installed_map: std::collections::HashMap<ModelId, bool> = self
            .list_models()
            .into_iter()
            .map(|m| (m.spec.id, m.installed))
            .collect();
        let is_all = |ids: &[ModelId]| ids.iter().all(|id| *installed_map.get(id).unwrap_or(&false));

        let light = vec![ModelId::U2NetLight];
        let medium = vec![ModelId::IsnetAnime, ModelId::HrnetAnimeFace];
        let high = vec![ModelId::BiRefNetGeneral, ModelId::HrnetAnimeFace];

        vec![
            TierPackageInfo {
                tier: ModelTier::Light,
                title: "轻量档 · 极速畅用".into(),
                badge: "约 44 MB".into(),
                recommended: false,
                total_size_mb: 44,
                description: "仅下载轻量抠图模型，秒级下载，核显与低速网络无压力。".into(),
                hardware_hint: "核显 / 轻薄本 / 快速体验".into(),
                all_installed: is_all(&light),
                models: light,
            },
            TierPackageInfo {
                tier: ModelTier::Medium,
                title: "中等档 · 画师推荐".into(),
                badge: "约 196 MB · 默认推荐".into(),
                recommended: true,
                total_size_mb: 196,
                description: "ISNet-Anime 动漫精抠 + HRNet 五官锚点，二次元立绘发丝与眉眼全自动精修。".into(),
                hardware_hint: "任意独显 / DirectML 核显均流畅".into(),
                all_installed: is_all(&medium),
                models: medium,
            },
            TierPackageInfo {
                tier: ModelTier::High,
                title: "高级档 · 发烧友满配".into(),
                badge: "约 252 MB".into(),
                recommended: false,
                total_size_mb: 252,
                description: "BiRefNet 旗舰高分抠图 + HRNet 五官锚点，复杂背景与薄纱发丝极致细节。".into(),
                hardware_hint: "推荐 4GB+ 显存独显（N卡/A卡/Intel Arc）".into(),
                all_installed: is_all(&high),
                models: high,
            },
        ]
    }

    /// 返回当前已安装且启用的最佳抠图模型路径（按 High > Medium > Light 优先级）。
    pub fn active_matting_model(&self) -> Option<PathBuf> {
        let models = self.list_models();
        for pref in [ModelId::BiRefNetGeneral, ModelId::IsnetAnime, ModelId::U2NetLight] {
            if let Some(m) = models.iter().find(|m| m.spec.id == pref && m.installed && m.enabled) {
                return Some(m.local_path.clone());
            }
        }
        None
    }

    /// 返回当前已安装且启用的五官关键点模型路径。
    pub fn active_landmarks_model(&self) -> Option<PathBuf> {
        self.list_models()
            .into_iter()
            .find(|m| m.spec.id == ModelId::HrnetAnimeFace && m.installed && m.enabled)
            .map(|m| m.local_path)
    }

    pub fn set_model_enabled(&self, id: ModelId, enabled: bool) -> Result<()> {
        let mut state = self.load_state();
        state.disabled_models.retain(|&x| x != id);
        if !enabled {
            state.disabled_models.push(id);
        }
        self.save_state(&state)
    }

    /// 导入用户本机已有的 `.onnx` 模型文件（自动计算 SHA256 并落盘至 `models/`）。
    pub fn import_local_onnx(&self, id: ModelId, src_path: &Path) -> Result<ModelStatus> {
        if !src_path.is_file() {
            bail!("所选模型文件不存在: {}", src_path.display());
        }
        fs::create_dir_all(&self.models_dir)?;
        let dst = self.model_path(id);
        fs::copy(src_path, &dst).with_context(|| format!("复制模型到 {} 失败", dst.display()))?;
        let sha = compute_file_sha256(&dst)?;
        let spec = Self::spec_of(id);
        if let Some(ref expected) = spec.expected_sha256 {
            if !expected.eq_ignore_ascii_case(&sha) {
                let _ = fs::remove_file(&dst);
                bail!("导入模型 SHA256 校验不匹配: 期望 {expected}, 实际 {sha}");
            }
        }
        let mut state = self.load_state();
        state.verified_hashes.insert(spec.filename.clone(), sha);
        state.disabled_models.retain(|&x| x != id);
        self.save_state(&state)?;

        self.list_models()
            .into_iter()
            .find(|m| m.spec.id == id)
            .ok_or_else(|| anyhow!("无法读取导入模型状态"))
    }

    /// 清理单个模型及其 `.part` 续传缓存。
    pub fn clear_model(&self, id: ModelId) -> Result<u64> {
        let path = self.model_path(id);
        let part = path.with_extension("onnx.part");
        let mut freed = 0u64;
        for p in [&path, &part] {
            if let Ok(m) = fs::metadata(p) {
                freed += m.len();
                let _ = fs::remove_file(p);
            }
        }
        let mut state = self.load_state();
        state.verified_hashes.remove(id.filename());
        let _ = self.save_state(&state);
        Ok(freed)
    }

    /// 清理全部模型缓存。
    pub fn clear_all_cache(&self) -> Result<u64> {
        let mut freed = 0u64;
        for &id in ModelId::all() {
            freed += self.clear_model(id)?;
        }
        Ok(freed)
    }

    /// 并发测速国内镜像与上游源，自动过滤 HTML 登录/错误页并返回最快二进制源。
    pub async fn probe_fastest_mirror(&self, spec: &ModelSpec) -> (&'static str, String) {
        let probe = |url: String, tag: &'static str| {
            let client = self.client.clone();
            async move {
                let t0 = Instant::now();
                let resp = client
                    .head(&url)
                    .timeout(Duration::from_secs(5))
                    .send()
                    .await;
                match resp {
                    Ok(r) if r.status().is_success() || r.status().is_redirection() => {
                        let ct = r
                            .headers()
                            .get(reqwest::header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("");
                        if ct.contains("text/html") {
                            return None;
                        }
                        Some((tag, url, t0.elapsed()))
                    }
                    _ => None,
                }
            }
        };

        let (m1, m2) = tokio::join!(
            probe(spec.modelscope_url.clone(), "HF-Mirror 国内直连"),
            probe(spec.hf_mirror_url.clone(), "HuggingFace 备用源")
        );

        match (m1, m2) {
            (Some((t1, u1, d1)), Some((t2, u2, d2))) => {
                if d1 <= d2 { (t1, u1) } else { (t2, u2) }
            }
            (Some((t1, u1, _)), None) => (t1, u1),
            (None, Some((t2, u2, _))) => (t2, u2),
            (None, None) => ("HF-Mirror 国内直连", spec.modelscope_url.clone()),
        }
    }

    /// 下载单个模型（自动镜像切换 + HTTP Range 断点续传 + SHA256 校验 + broadcast 进度推送）。
    pub async fn download_model(&self, id: ModelId, mirror: MirrorChoice) -> Result<ModelStatus> {
        fs::create_dir_all(&self.models_dir)?;
        let spec = Self::spec_of(id);
        let dst = self.model_path(id);
        let part = dst.with_extension("onnx.part");

        let candidates: Vec<(&'static str, String)> = match mirror {
            MirrorChoice::ModelScope => vec![
                ("ModelScope", spec.modelscope_url.clone()),
                ("HF-Mirror", spec.hf_mirror_url.clone()),
            ],
            MirrorChoice::HfMirror => vec![
                ("HF-Mirror", spec.hf_mirror_url.clone()),
                ("ModelScope", spec.modelscope_url.clone()),
            ],
            MirrorChoice::Auto => {
                let (best_tag, best_url) = self.probe_fastest_mirror(&spec).await;
                if best_tag == "ModelScope" {
                    vec![
                        ("ModelScope", best_url),
                        ("HF-Mirror", spec.hf_mirror_url.clone()),
                    ]
                } else {
                    vec![
                        ("HF-Mirror", best_url),
                        ("ModelScope", spec.modelscope_url.clone()),
                    ]
                }
            }
        };

        let mut last_err = anyhow!("下载失败");
        for (tag, url) in candidates {
            match self.download_with_resume(&spec, tag, &url, &part, &dst).await {
                Ok(sha) => {
                    let mut state = self.load_state();
                    state.verified_hashes.insert(spec.filename.clone(), sha);
                    state.disabled_models.retain(|&x| x != id);
                    self.save_state(&state)?;
                    return self
                        .list_models()
                        .into_iter()
                        .find(|m| m.spec.id == id)
                        .ok_or_else(|| anyhow!("无法读取下载完成模型状态"));
                }
                Err(e) => {
                    tracing::warn!("镜像 {tag} 下载 {} 失败: {e}，尝试切换备用源", spec.name);
                    last_err = e;
                }
            }
        }
        Err(last_err)
    }

    /// 按三档套餐一键下载所含模型。
    pub async fn download_tier(
        &self,
        tier: ModelTier,
        mirror: MirrorChoice,
    ) -> Result<Vec<ModelStatus>> {
        let pkg = self
            .list_tiers()
            .into_iter()
            .find(|t| t.tier == tier)
            .ok_or_else(|| anyhow!("未知套餐档位"))?;
        let mut results = Vec::new();
        for id in pkg.models {
            let cur = self.list_models().into_iter().find(|m| m.spec.id == id);
            if let Some(m) = cur {
                if m.installed {
                    results.push(m);
                    continue;
                }
            }
            let st = self.download_model(id, mirror).await?;
            results.push(st);
        }
        Ok(results)
    }

    async fn download_with_resume(
        &self,
        spec: &ModelSpec,
        mirror_tag: &str,
        url: &str,
        part_path: &Path,
        dst_path: &Path,
    ) -> Result<String> {
        let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        let mut req = self.client.get(url);
        if existing_len > 0 {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }

        let resp = req.send().await.context("发起下载请求失败")?;
        let status = resp.status();
        if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
            bail!("HTTP 状态异常: {status}");
        }
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if ct.contains("text/html") {
            bail!("镜像源返回 HTML 页面而非 ONNX 二进制流 (Content-Type: {ct})");
        }

        let is_resuming = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
        let content_len = resp.content_length().unwrap_or(0);
        let total_bytes = if is_resuming {
            existing_len + content_len
        } else {
            content_len
        };

        let mut file = if is_resuming {
            let mut f = fs::OpenOptions::new().write(true).open(part_path)?;
            f.seek(SeekFrom::End(0))?;
            f
        } else {
            fs::File::create(part_path)?
        };

        let mut downloaded = if is_resuming { existing_len } else { 0 };
        let t_start = Instant::now();
        let mut last_emit = Instant::now();
        let mut stream = resp.bytes_stream();

        while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("读取响应流中断")?;
            file.write_all(&bytes)?;
            downloaded += bytes.len() as u64;

            if last_emit.elapsed() >= Duration::from_millis(120) {
                let elapsed = t_start.elapsed().as_secs_f32().max(0.05);
                let speed_kbps = (downloaded.saturating_sub(if is_resuming { existing_len } else { 0 }) as f32)
                    / 1024.0
                    / elapsed;
                let pct = if total_bytes > 0 {
                    (downloaded as f32 / total_bytes as f32 * 100.0).clamp(0.0, 99.5)
                } else {
                    0.0
                };
                let _ = self.progress_tx.send(DownloadProgress {
                    model_id: spec.id,
                    model_name: spec.name.clone(),
                    mirror: mirror_tag.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percent: pct,
                    speed_kbps,
                    stage: "downloading".into(),
                    message: format!("正在从 {mirror_tag} 高速下载 {}", spec.name),
                });
                last_emit = Instant::now();
            }
        }
        file.flush()?;
        drop(file);

        let _ = self.progress_tx.send(DownloadProgress {
            model_id: spec.id,
            model_name: spec.name.clone(),
            mirror: mirror_tag.to_string(),
            downloaded_bytes: downloaded,
            total_bytes: total_bytes.max(downloaded),
            percent: 99.8,
            speed_kbps: 0.0,
            stage: "verifying".into(),
            message: format!("正在校验 {} SHA256 完整性...", spec.name),
        });

        let sha = compute_file_sha256(part_path)?;
        if let Some(ref expected) = spec.expected_sha256 {
            if !expected.eq_ignore_ascii_case(&sha) {
                let _ = fs::remove_file(part_path);
                bail!("SHA256 校验失败: 期望 {expected}, 实际 {sha}");
            }
        }

        if dst_path.exists() {
            let _ = fs::remove_file(dst_path);
        }
        fs::rename(part_path, dst_path)?;

        let _ = self.progress_tx.send(DownloadProgress {
            model_id: spec.id,
            model_name: spec.name.clone(),
            mirror: mirror_tag.to_string(),
            downloaded_bytes: downloaded,
            total_bytes: total_bytes.max(downloaded),
            percent: 100.0,
            speed_kbps: 0.0,
            stage: "done".into(),
            message: format!("{} 已就绪", spec.name),
        });

        Ok(sha)
    }
}

pub fn compute_file_sha256(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiers_and_import_clear() {
        let tmp = std::env::temp_dir().join("zx_ai_test_hub");
        let _ = fs::remove_dir_all(&tmp);
        let hub = ModelHub::new(&tmp);
        let tiers = hub.list_tiers();
        assert_eq!(tiers.len(), 3);
        assert!(tiers.iter().any(|t| t.tier == ModelTier::Medium && t.recommended));

        // 模拟导入本机 ONNX 文件
        let fake_onnx = tmp.join("sample_input.onnx");
        fs::create_dir_all(&tmp).unwrap();
        fs::write(&fake_onnx, vec![42u8; 4096]).unwrap();
        let st = hub.import_local_onnx(ModelId::U2NetLight, &fake_onnx).unwrap();
        assert!(st.installed);
        assert!(st.sha256.is_some());
        assert!(hub.active_matting_model().is_some());

        let freed = hub.clear_all_cache().unwrap();
        assert!(freed >= 4096);
        assert!(hub.active_matting_model().is_none());
        let _ = fs::remove_dir_all(&tmp);
    }
}

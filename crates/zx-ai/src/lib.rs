//! 《诛仙绘境》ZX Blueprint Studio — 本地 AI 推理、国内镜像模型中心与视觉大模型策划 (`zx-ai`)

pub mod directml;
pub mod model_hub;
pub mod vlm_planner;

pub use directml::{
    probe_directml_status, run_face_landmarks_onnx, run_matting_onnx, DirectMlStatus,
    FaceLandmarks, LandmarkPoint,
};
pub use model_hub::{
    DownloadProgress, MirrorChoice, ModelHub, ModelId, ModelInfo, ModelSpec, ModelStatus,
    ModelTier, TierPackageInfo,
};
pub use vlm_planner::{
    load_user_config, save_user_config, ArtisanPlan, UserConfig, VlmConfig, VlmPlannerClient,
    VlmProviderPreset,
};

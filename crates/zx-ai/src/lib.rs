//! 《诛仙绘境》ZX Blueprint Studio — 本地 AI 推理、国内镜像模型中心、视觉大模型策划与扁平矢量图生图助手 (`zx-ai`)

pub mod directml;
pub mod img2img;
pub mod model_hub;
pub mod vlm_planner;

pub use directml::{
    probe_directml_status, run_face_landmarks_onnx, run_matting_onnx, DirectMlStatus,
    FaceLandmarks, LandmarkPoint,
};
pub use img2img::{
    builtin_stylize_prompts, compose_prompt, stylize_image_via_api,
    zx_official_palette_constraint_text, Img2ImgConfig, Img2ImgProvider, StylizePromptTemplate,
};
pub use model_hub::{
    DownloadProgress, MirrorChoice, ModelHub, ModelId, ModelInfo, ModelSpec, ModelStatus,
    ModelTier, TierPackageInfo,
};
pub use vlm_planner::{
    load_user_config, save_user_config, ArtisanPlan, UserConfig, VlmConfig, VlmPlannerClient,
    VlmProviderPreset,
};

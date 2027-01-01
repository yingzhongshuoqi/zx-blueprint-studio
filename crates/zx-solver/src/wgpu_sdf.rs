//! 跨 N卡 / A卡 / Intel 核显 `wgpu` DX12/Vulkan Compute Shader 解析 SDF 联合精修加速引擎，
//! 以及 100% 同构的 `rayon` CPU 多核回退实现（支持 `--cpu-only` 强制回退）。

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use zx_core::palette::{
    clamp_sticker, eval_shape_sdf, paster_id_to_index, shape_id_to_index, Sticker, PALETTE_IDS,
    PALETTE_RGB,
};

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);
const MAX_SESSION_CAND_CHUNK: usize = 256;
const LARGE_ROI_CAND_CHUNK: usize = 64;
const LARGE_ROI_TILE_THRESHOLD: u32 = 1024;
const MAX_READBACK_BYTES: usize = 12 * 1024 * 1024;

pub const CR: f32 = 0.55677644; // sqrt(0.31)
pub const CG: f32 = 0.60000000; // sqrt(0.36)
pub const CB: f32 = 0.57445626; // sqrt(0.33)

/// GPU 硬件加速设备信息。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub available: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuUniforms {
    img_w: u32,
    img_h: u32,
    tile_x0: u32,
    tile_y0: u32,
    tile_w: u32,
    tile_h: u32,
    num_cands: u32,
    tiles_per_cand: u32,
    aa_eps: f32,
    transparent_mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuCandidate {
    pub cx: f32,
    pub cy: f32,
    pub sx: f32,
    pub sy: f32,
    pub cos_r: f32,
    pub sin_r: f32,
    pub shape_idx: u32,
    pub alpha: f32,
    pub pr: f32,
    pub pg: f32,
    pub pb: f32,
    pub _pad: f32,
}

impl GpuCandidate {
    pub fn from_sticker(s: &Sticker, scale: f64) -> Self {
        let (cx, cy) = s.center();
        let rad = (s.rotation as f64).to_radians();
        let c_idx = paster_id_to_index(s.paster_id).unwrap_or(17);
        let rgb = PALETTE_RGB[c_idx];
        Self {
            cx: (cx * scale) as f32,
            cy: (cy * scale) as f32,
            sx: (s.size_x * scale) as f32,
            sy: (s.size_y * scale) as f32,
            cos_r: rad.cos() as f32,
            sin_r: rad.sin() as f32,
            shape_idx: shape_id_to_index(s.shape_id).unwrap_or(0) as u32,
            alpha: (s.transparency.clamp(1, 100) as f32) * 0.01,
            pr: rgb[0] as f32 * CR,
            pg: rgb[1] as f32 * CG,
            pb: rgb[2] as f32 * CB,
            _pad: 0.0,
        }
    }
}

struct GpuBackend {
    id: u64,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    stats_pipeline: wgpu::ComputePipeline,
    grad_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// 持久化显存会话：`target_buf` 与 `weight_buf` 全程常驻显存，支持局部刷新 `under_buf`/`over_trans_buf`。
pub struct GpuCanvasSession {
    backend_id: u64,
    img_w: u32,
    img_h: u32,
    transparent_mode: bool,
    scratch: Mutex<GpuSessionScratch>,
}

struct GpuSessionScratch {
    u_buf: wgpu::Buffer,
    c_buf: wgpu::Buffer,
    _target_buf: wgpu::Buffer,
    under_buf: wgpu::Buffer,
    over_buf: wgpu::Buffer,
    _weight_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    out_cap_bytes: usize,
    cand_cap_count: usize,
}

/// 10 标量充分统计量选色结果。
#[derive(Debug, Clone, Copy)]
pub struct BatchEvalResult {
    pub best_cand_idx: usize,
    pub best_paster_id: i32,
    pub best_gain: f64,
}

/// 可微连续 SDF 参数梯度与像素加权平方损失（`d_rot` 为角度制 `deg^-1`）。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct SdfGradResult {
    pub d_cx: f32,
    pub d_cy: f32,
    pub d_sx: f32,
    pub d_sy: f32,
    pub d_rot: f32,
    pub loss: f32,
}

/// 跨显卡解析 SDF 加速器（自动优先 DX12 / Vulkan GPU，支持无痛 `--cpu-only` Rayon 回退）。
pub struct SdfAccelerator {
    gpu: Option<GpuBackend>,
    info: GpuDeviceInfo,
}

/// 枚举本机所有可用 DX12 / Vulkan GPU 适配器（兼容 NVIDIA / AMD / Intel 核显）。
pub fn enumerate_gpu_devices() -> Vec<GpuDeviceInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::DX12 | wgpu::Backends::VULKAN);
    let mut out = Vec::new();
    for ad in adapters {
        let info = ad.get_info();
        out.push(GpuDeviceInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            available: true,
        });
    }
    if out.is_empty() {
        out.push(GpuDeviceInfo {
            name: "Rayon 多核 CPU 回退引擎".to_string(),
            backend: "Cpu".to_string(),
            device_type: "Cpu".to_string(),
            available: true,
        });
    }
    out
}

impl SdfAccelerator {
    pub fn new(cpu_only: bool) -> Self {
        if cpu_only {
            return Self {
                gpu: None,
                info: GpuDeviceInfo {
                    name: format!("Rayon CPU ({} 线程)", rayon::current_num_threads()),
                    backend: "Cpu".to_string(),
                    device_type: "Cpu".to_string(),
                    available: true,
                },
            };
        }

        match Self::try_init_wgpu() {
            Some((backend, info)) => Self {
                gpu: Some(backend),
                info,
            },
            None => Self {
                gpu: None,
                info: GpuDeviceInfo {
                    name: format!("Rayon CPU 回退 ({} 线程)", rayon::current_num_threads()),
                    backend: "Cpu".to_string(),
                    device_type: "Cpu".to_string(),
                    available: true,
                },
            },
        }
    }

    fn try_init_wgpu() -> Option<(GpuBackend, GpuDeviceInfo)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;

        let ad_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("zx-sdf-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zx-sdf-refine-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sdf_refine.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zx-sdf-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zx-sdf-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zx-sdf-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let stats_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zx-sdf-stats-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("eval_stats"),
            compilation_options: Default::default(),
            cache: None,
        });

        let grad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zx-sdf-grad-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("eval_grad"),
            compilation_options: Default::default(),
            cache: None,
        });

        let info = GpuDeviceInfo {
            name: ad_info.name,
            backend: format!("{:?}", ad_info.backend),
            device_type: format!("{:?}", ad_info.device_type),
            available: true,
        };

        Some((
            GpuBackend {
                id: NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
                device,
                queue,
                pipeline,
                stats_pipeline,
                grad_pipeline,
                bind_group_layout,
            },
            info,
        ))
    }

    pub fn info(&self) -> &GpuDeviceInfo {
        &self.info
    }

    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// 创建常驻显存画布会话：一次性上传 `target_buf` 与 `weight_buf`，并预分配可复用临时缓冲。
    pub fn create_canvas_session(
        &self,
        img_w: u32,
        img_h: u32,
        target_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
    ) -> Option<GpuCanvasSession> {
        use wgpu::util::DeviceExt;

        let gpu = self.gpu.as_ref()?;
        let expected_pixels = (img_w as usize).checked_mul(img_h as usize)?;
        if expected_pixels == 0
            || target_buf.len() != expected_pixels
            || weight_buf.len() != expected_pixels
        {
            return None;
        }

        let pix_vec4_bytes = (expected_pixels * std::mem::size_of::<[f32; 4]>()) as u64;
        let cand_cap_count = MAX_SESSION_CAND_CHUNK;
        let max_tiles = (img_w.div_ceil(16) as usize) * (img_h.div_ceil(16) as usize);
        let one_cand_bytes = max_tiles.max(1) * 10 * std::mem::size_of::<f32>();
        let out_cap_bytes = (LARGE_ROI_CAND_CHUNK * one_cand_bytes)
            .min(MAX_READBACK_BYTES)
            .max(one_cand_bytes)
            .max(256 * 1024);

        let u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-u"),
            size: std::mem::size_of::<GpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let c_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-cands"),
            size: (cand_cap_count * std::mem::size_of::<GpuCandidate>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let t_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zx-sess-target"),
                contents: bytemuck::cast_slice(target_buf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let under_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-under"),
            size: pix_vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let over_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-over"),
            size: pix_vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let w_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zx-sess-weight"),
                contents: bytemuck::cast_slice(weight_buf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-out"),
            size: out_cap_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zx-sess-read"),
            size: out_cap_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zx-sess-bg"),
            layout: &gpu.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: t_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: under_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: over_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        Some(GpuCanvasSession {
            backend_id: gpu.id,
            img_w,
            img_h,
            transparent_mode,
            scratch: Mutex::new(GpuSessionScratch {
                u_buf,
                c_buf,
                _target_buf: t_buf,
                under_buf,
                over_buf,
                _weight_buf: w_buf,
                out_buf,
                read_buf,
                bind_group,
                out_cap_bytes,
                cand_cap_count,
            }),
        })
    }

    /// 批量计算每个候选贴纸在给定 ROI 内的 10 标量充分统计量：
    /// `(sm2, smdr, smdg, smdb, smud, sm2ur, sm2ug, sm2ub, sm2u2, vis_cov)`。
    /// 当 `session` 为 `None` 或 GPU 不可用时，自动无缝回退至 100% 数值等价的多核 Rayon CPU。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_sufficient_stats(
        &self,
        session: Option<&GpuCanvasSession>,
        img_w: u32,
        img_h: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Vec<[f64; 10]> {
        if cands.is_empty() {
            return Vec::new();
        }
        let clamped_tile = [
            tile[0].min(img_w),
            tile[1].min(img_h),
            tile[2].min(img_w),
            tile[3].min(img_h),
        ];
        let tile_w = clamped_tile[2].saturating_sub(clamped_tile[0]);
        let tile_h = clamped_tile[3].saturating_sub(clamped_tile[1]);
        let expected_pixels = (img_w as usize).saturating_mul(img_h as usize);
        if tile_w == 0
            || tile_h == 0
            || expected_pixels == 0
            || target_buf.len() != expected_pixels
            || under_buf.len() != expected_pixels
            || over_trans_buf.len() != expected_pixels
            || weight_buf.len() != expected_pixels
        {
            return vec![[0.0; 10]; cands.len()];
        }

        if let (Some(gpu), Some(sess)) = (self.gpu.as_ref(), session) {
            if sess.backend_id == gpu.id
                && sess.img_w == img_w
                && sess.img_h == img_h
                && sess.transparent_mode == transparent_mode
            {
                if let Some(res) = Self::dispatch_gpu_stats_session(
                    gpu,
                    sess,
                    clamped_tile,
                    cands,
                    under_buf,
                    over_trans_buf,
                    aa_eps,
                ) {
                    return res;
                }
            }
        }

        Self::eval_cpu_batch_stats(
            img_w,
            clamped_tile,
            cands,
            target_buf,
            under_buf,
            over_trans_buf,
            weight_buf,
            transparent_mode,
            aa_eps,
        )
    }

    /// 基于 10 标量充分统计量在 O(20) 复杂度内精确选出纯实色 (`Transparency = 100`) 最优 `PasterId` 与增益。
    pub fn select_best_solid_from_stats(
        stats: &[[f64; 10]],
        allowed_palette_indices: &[usize],
        pal_p: &[[f32; 3]; 20],
        pal_p2: &[f32; 20],
    ) -> Vec<BatchEvalResult> {
        stats
            .iter()
            .enumerate()
            .map(|(idx, st)| {
                let sm2 = st[0];
                if sm2 < 1e-6 || allowed_palette_indices.is_empty() {
                    return BatchEvalResult {
                        best_cand_idx: idx,
                        best_paster_id: 364341,
                        best_gain: -1e30,
                    };
                }
                let smdr = st[1];
                let smdg = st[2];
                let smdb = st[3];
                let smud = st[4];
                let sm2ur = st[5];
                let sm2ug = st[6];
                let sm2ub = st[7];
                let sm2u2 = st[8];

                let mut best_gain = -1e30f64;
                let mut best_pid = 364341i32;
                for &k in allowed_palette_indices {
                    if k >= 20 {
                        continue;
                    }
                    let pr = pal_p[k][0] as f64;
                    let pg = pal_p[k][1] as f64;
                    let pb = pal_p[k][2] as f64;
                    let num = pr * smdr + pg * smdg + pb * smdb - smud;
                    let den = sm2 * (pal_p2[k] as f64)
                        - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub)
                        + sm2u2;
                    let g = 2.0 * num - den;
                    if g > best_gain {
                        best_gain = g;
                        best_pid = PALETTE_IDS[k];
                    }
                }
                BatchEvalResult {
                    best_cand_idx: idx,
                    best_paster_id: best_pid,
                    best_gain,
                }
            })
            .collect()
    }

    fn upload_tile_context(
        gpu: &GpuBackend,
        scratch: &GpuSessionScratch,
        img_w: u32,
        tile: [u32; 4],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
    ) {
        let w = img_w as usize;
        let x0 = tile[0] as usize;
        let y0 = tile[1] as usize;
        let y1 = tile[3] as usize;
        let tw = (tile[2] - tile[0]) as usize;
        let th = (tile[3] - tile[1]) as usize;
        if tw * 2 <= w && th <= 128 {
            for y in y0..y1 {
                let pix_start = y * w + x0;
                let byte_off = (pix_start * std::mem::size_of::<[f32; 4]>()) as u64;
                gpu.queue.write_buffer(
                    &scratch.under_buf,
                    byte_off,
                    bytemuck::cast_slice(&under_buf[pix_start..pix_start + tw]),
                );
                gpu.queue.write_buffer(
                    &scratch.over_buf,
                    byte_off,
                    bytemuck::cast_slice(&over_trans_buf[pix_start..pix_start + tw]),
                );
            }
        } else {
            let pix_start = y0 * w;
            let pix_end = y1 * w;
            let byte_off = (pix_start * std::mem::size_of::<[f32; 4]>()) as u64;
            gpu.queue.write_buffer(
                &scratch.under_buf,
                byte_off,
                bytemuck::cast_slice(&under_buf[pix_start..pix_end]),
            );
            gpu.queue.write_buffer(
                &scratch.over_buf,
                byte_off,
                bytemuck::cast_slice(&over_trans_buf[pix_start..pix_end]),
            );
        }
    }

    /// 向 `GpuCanvasSession` 的 `tile` 区域一次性上传当前轮次的 `under_buf` 与 `over_trans_buf` 上下文，
    /// 供后续连续多步 `eval_batch_sdf_gradients(..., skip_ctx_upload = true)` 直接复用，消除重复 PCIe 传输。
    pub fn upload_layer_context(
        &self,
        session: &GpuCanvasSession,
        tile: [u32; 4],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
    ) -> bool {
        let Some(gpu) = self.gpu.as_ref() else {
            return false;
        };
        if session.backend_id != gpu.id {
            return false;
        }
        let expected_pixels = (session.img_w as usize).saturating_mul(session.img_h as usize);
        if expected_pixels == 0
            || under_buf.len() != expected_pixels
            || over_trans_buf.len() != expected_pixels
        {
            return false;
        }
        let clamped_tile = [
            tile[0].min(session.img_w),
            tile[1].min(session.img_h),
            tile[2].min(session.img_w),
            tile[3].min(session.img_h),
        ];
        if clamped_tile[2] <= clamped_tile[0] || clamped_tile[3] <= clamped_tile[1] {
            return false;
        }
        let Ok(scratch) = session.scratch.lock() else {
            return false;
        };
        Self::upload_tile_context(
            gpu,
            &scratch,
            session.img_w,
            clamped_tile,
            under_buf,
            over_trans_buf,
        );
        true
    }

    /// 在 `GpuCanvasSession`（或 CPU Rayon 回退）上批量计算候选贴纸的软光栅化 SDF 连续参数梯度。
    /// 当 `skip_ctx_upload == true` 且 `session` 有效时，直接复用已缓存的显存 `under`/`over` 上下文；
    /// 保持 WGSL 既有 7 个 Buffer 绑定不变；`d_rot` 单位锁死为角度制 `deg^-1`。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_sdf_gradients(
        &self,
        session: Option<&GpuCanvasSession>,
        img_w: u32,
        img_h: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
        skip_ctx_upload: bool,
    ) -> Vec<SdfGradResult> {
        if cands.is_empty() {
            return Vec::new();
        }
        let clamped_tile = [
            tile[0].min(img_w),
            tile[1].min(img_h),
            tile[2].min(img_w),
            tile[3].min(img_h),
        ];
        let tile_w = clamped_tile[2].saturating_sub(clamped_tile[0]);
        let tile_h = clamped_tile[3].saturating_sub(clamped_tile[1]);
        let expected_pixels = (img_w as usize).saturating_mul(img_h as usize);
        if tile_w == 0 || tile_h == 0 || expected_pixels == 0 {
            return vec![SdfGradResult::default(); cands.len()];
        }

        if let (Some(gpu), Some(sess)) = (self.gpu.as_ref(), session) {
            if sess.backend_id == gpu.id
                && sess.img_w == img_w
                && sess.img_h == img_h
                && sess.transparent_mode == transparent_mode
                && (skip_ctx_upload
                    || (under_buf.len() == expected_pixels
                        && over_trans_buf.len() == expected_pixels))
            {
                if let Some(res) = Self::dispatch_gpu_grad_session(
                    gpu,
                    sess,
                    clamped_tile,
                    cands,
                    under_buf,
                    over_trans_buf,
                    aa_eps,
                    skip_ctx_upload,
                ) {
                    return res;
                }
            }
        }

        if target_buf.len() != expected_pixels
            || under_buf.len() != expected_pixels
            || over_trans_buf.len() != expected_pixels
            || weight_buf.len() != expected_pixels
        {
            return vec![SdfGradResult::default(); cands.len()];
        }

        Self::eval_cpu_batch_grads(
            img_w,
            clamped_tile,
            cands,
            target_buf,
            under_buf,
            over_trans_buf,
            weight_buf,
            transparent_mode,
            aa_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gpu_grad_session(
        gpu: &GpuBackend,
        sess: &GpuCanvasSession,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        aa_eps: f32,
        skip_ctx_upload: bool,
    ) -> Option<Vec<SdfGradResult>> {
        let tile_w = tile[2] - tile[0];
        let tile_h = tile[3] - tile[1];
        let wg_x = tile_w.div_ceil(16);
        let wg_y = tile_h.div_ceil(16);
        let tiles_per_cand = wg_x * wg_y;
        if tiles_per_cand == 0 {
            return None;
        }

        let scratch = sess.scratch.lock().ok()?;
        let bytes_per_cand = (tiles_per_cand as usize) * 6 * std::mem::size_of::<f32>();
        if bytes_per_cand > scratch.out_cap_bytes {
            return None;
        }
        let max_by_mem = (scratch.out_cap_bytes / bytes_per_cand).max(1);
        let roi_cap = if tiles_per_cand > LARGE_ROI_TILE_THRESHOLD {
            LARGE_ROI_CAND_CHUNK
        } else {
            MAX_SESSION_CAND_CHUNK
        };
        let chunk_size = max_by_mem.min(roi_cap).min(scratch.cand_cap_count).max(1);

        if !skip_ctx_upload {
            Self::upload_tile_context(gpu, &scratch, sess.img_w, tile, under_buf, over_trans_buf);
        }

        let mut results = Vec::with_capacity(cands.len());
        let tpc = tiles_per_cand as usize;
        for chunk in cands.chunks(chunk_size) {
            let num_cands = chunk.len() as u32;
            let uniforms = GpuUniforms {
                img_w: sess.img_w,
                img_h: sess.img_h,
                tile_x0: tile[0],
                tile_y0: tile[1],
                tile_w,
                tile_h,
                num_cands,
                tiles_per_cand,
                aa_eps,
                transparent_mode: if sess.transparent_mode { 1 } else { 0 },
                _pad0: 0,
                _pad1: 0,
            };
            gpu.queue
                .write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uniforms));
            gpu.queue
                .write_buffer(&scratch.c_buf, 0, bytemuck::cast_slice(chunk));

            let out_bytes = (chunk.len() * bytes_per_cand) as u64;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zx-sdf-grad-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("zx-sdf-grad-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gpu.grad_pipeline);
                pass.set_bind_group(0, &scratch.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, num_cands);
            }
            enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.read_buf, 0, out_bytes);
            gpu.queue.submit(Some(enc.finish()));

            let slice = scratch.read_buf.slice(0..out_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            gpu.device.poll(wgpu::Maintain::Wait);
            rx.recv().ok()?.ok()?;

            let mapped = slice.get_mapped_range();
            let partials: &[f32] = bytemuck::cast_slice(&mapped);
            for c in 0..chunk.len() {
                let mut acc = [0.0f64; 6];
                let cand_base = c * tpc * 6;
                for t in 0..tpc {
                    let tb = cand_base + t * 6;
                    for k in 0..6 {
                        acc[k] += partials[tb + k] as f64;
                    }
                }
                results.push(SdfGradResult {
                    d_cx: acc[0] as f32,
                    d_cy: acc[1] as f32,
                    d_sx: acc[2] as f32,
                    d_sy: acc[3] as f32,
                    d_rot: acc[4] as f32,
                    loss: acc[5] as f32,
                });
            }
            drop(mapped);
            scratch.read_buf.unmap();
        }
        Some(results)
    }

    /// 与 `sdf_refine.wgsl` 完全等价的 CPU 端连续 SDF（直接使用 `cos_r/sin_r`，避免角度往返舍入漂移）
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_shape_sdf_cs(
        shape_idx: u32,
        px: f32,
        py: f32,
        cx: f32,
        cy: f32,
        sx: f32,
        sy: f32,
        cos_r: f32,
        sin_r: f32,
    ) -> f32 {
        #[inline]
        fn eval_poly(lx: f32, ly: f32, sx: f32, sy: f32, verts: &[[f32; 2]]) -> f32 {
            let n = verts.len();
            let mut min_d2 = 1e20f32;
            let mut inside = false;
            let mut j = n - 1;
            for i in 0..n {
                let ax = verts[j][0] * sx;
                let ay = verts[j][1] * sy;
                let bx = verts[i][0] * sx;
                let by = verts[i][1] * sy;
                let ex = bx - ax;
                let ey = by - ay;
                let wx = lx - ax;
                let wy = ly - ay;
                let e2 = ex * ex + ey * ey;
                let t = if e2 > 1e-10 {
                    ((wx * ex + wy * ey) / e2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = wx - ex * t;
                let dy = wy - ey * t;
                min_d2 = min_d2.min(dx * dx + dy * dy);
                if (ay > ly) != (by > ly) {
                    let x_int = ax + (ly - ay) * (bx - ax) / (by - ay);
                    if lx < x_int {
                        inside = !inside;
                    }
                }
                j = i;
            }
            let d = min_d2.sqrt();
            if inside { -d } else { d }
        }

        const TRI_VERTS: [[f32; 2]; 3] = [[0.0, -0.5], [0.5, 0.5], [-0.5, 0.5]];
        const HEX_VERTS: [[f32; 2]; 6] = [
            [-0.25, -0.433013],
            [0.25, -0.433013],
            [0.50, 0.0],
            [0.25, 0.433013],
            [-0.25, 0.433013],
            [-0.50, 0.0],
        ];
        const TRAP_VERTS: [[f32; 2]; 4] =
            [[-0.3, -0.3], [0.3, -0.3], [0.5, 0.3], [-0.5, 0.3]];
        const PARA_VERTS: [[f32; 2]; 4] = [
            [-0.5, -0.3125],
            [0.1666667, -0.3125],
            [0.5, 0.3125],
            [-0.1666667, 0.3125],
        ];
        const STAR_VERTS: [[f32; 2]; 10] = [
            [0.0, -0.475528],
            [0.118034, -0.112257],
            [0.50, -0.112257],
            [0.190983, 0.112257],
            [0.309017, 0.475528],
            [0.0, 0.251014],
            [-0.309017, 0.475528],
            [-0.190983, 0.112257],
            [-0.50, -0.112257],
            [-0.118034, -0.112257],
        ];
        const HEART_VERTS: [[f32; 2]; 44] = [
            [0.00000000, -0.20348837],
            [0.01744186, -0.25581395],
            [0.04069767, -0.30232558],
            [0.07558140, -0.33720930],
            [0.11046512, -0.36627907],
            [0.15116279, -0.38604651],
            [0.19186047, -0.39651163],
            [0.23837209, -0.39883721],
            [0.28488372, -0.39534884],
            [0.32558140, -0.38604651],
            [0.36627907, -0.36976744],
            [0.40697674, -0.34186047],
            [0.44186047, -0.30697674],
            [0.47093023, -0.25930233],
            [0.49069767, -0.20930233],
            [0.50000000, -0.15116279],
            [0.49534884, -0.09302326],
            [0.47674419, -0.03255814],
            [0.44186047, 0.03837209],
            [0.38953488, 0.10930233],
            [0.32558140, 0.17906977],
            [0.24418605, 0.24302326],
            [0.00000000, 0.40116279],
            [-0.24418605, 0.24302326],
            [-0.32558140, 0.17906977],
            [-0.38953488, 0.10930233],
            [-0.44186047, 0.03837209],
            [-0.47674419, -0.03255814],
            [-0.49534884, -0.09302326],
            [-0.50000000, -0.15116279],
            [-0.49069767, -0.20930233],
            [-0.47093023, -0.25930233],
            [-0.44186047, -0.30697674],
            [-0.40697674, -0.34186047],
            [-0.36627907, -0.36976744],
            [-0.32558140, -0.38604651],
            [-0.28488372, -0.39534884],
            [-0.23837209, -0.39883721],
            [-0.19186047, -0.39651163],
            [-0.15116279, -0.38604651],
            [-0.11046512, -0.36627907],
            [-0.07558140, -0.33720930],
            [-0.04069767, -0.30232558],
            [-0.01744186, -0.25581395],
        ];

        let dx = px - cx;
        let dy = py - cy;
        let lx = dx * cos_r + dy * sin_r;
        let ly = -dx * sin_r + dy * cos_r;
        let hw = (sx * 0.5).max(1e-4);
        let hh = (sy * 0.5).max(1e-4);

        match shape_idx {
            0 => {
                let qx = lx.abs() - hw;
                let qy = ly.abs() - hh;
                let ox = qx.max(0.0);
                let oy = qy.max(0.0);
                (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0)
            }
            1 => eval_poly(lx, ly, sx, sy, &TRI_VERTS),
            2 => {
                let nx = lx / hw;
                let ny = ly / hh;
                let k0 = (nx * nx + ny * ny).sqrt();
                if k0 < 1e-6 {
                    -hw.min(hh)
                } else {
                    let k1x = lx / (hw * hw);
                    let k1y = ly / (hh * hh);
                    let k1 = (k1x * k1x + k1y * k1y).sqrt();
                    k0 * (k0 - 1.0) / k1.max(1e-6)
                }
            }
            3 => eval_poly(lx, ly, sx, sy, &HEX_VERTS),
            4 => eval_poly(lx, ly, sx, sy, &TRAP_VERTS),
            5 => eval_poly(lx, ly, sx, sy, &PARA_VERTS),
            6 => eval_poly(lx, ly, sx, sy, &HEART_VERTS),
            _ => eval_poly(lx, ly, sx, sy, &STAR_VERTS),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cpu_batch_grads(
        img_w: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Vec<SdfGradResult> {
        let w = img_w as usize;
        let eps = aa_eps.max(1e-3);
        let d_xy = 0.25f32;
        let d_rot = 0.5f32;
        let cos_d: f32 = 0.99996192306;
        let sin_d: f32 = 0.00872653550;
        cands
            .par_iter()
            .map(|c| {
                let d_s_base = (0.01 * c.sx.max(c.sy)).max(0.25);
                let sx_p = c.sx + d_s_base;
                let sx_m = (c.sx - d_s_base).max(1.0);
                let sy_p = c.sy + d_s_base;
                let sy_m = (c.sy - d_s_base).max(1.0);
                let denom_sx = (sx_p - sx_m).max(1e-4);
                let denom_sy = (sy_p - sy_m).max(1e-4);
                let cos_p = c.cos_r * cos_d - c.sin_r * sin_d;
                let sin_p = c.sin_r * cos_d + c.cos_r * sin_d;
                let cos_m = c.cos_r * cos_d + c.sin_r * sin_d;
                let sin_m = c.sin_r * cos_d - c.cos_r * sin_d;

                let mut acc = [0.0f64; 6];
                for y in tile[1]..tile[3] {
                    let row_off = (y as usize) * w;
                    let py = y as f32 + 0.5;
                    for x in tile[0]..tile[2] {
                        let idx = row_off + (x as usize);
                        let px = x as f32 + 0.5;
                        let ov = over_trans_buf[idx];
                        let m = ov[3];
                        let und = under_buf[idx];
                        let tgt = target_buf[idx];
                        let wt = weight_buf[idx];

                        let cov = if m > 1e-5 {
                            let sdf = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, c.sx, c.sy, c.cos_r, c.sin_r,
                            );
                            (0.5 - sdf / eps).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };

                        let am = c.alpha * cov * m;
                        let pred_r = ov[0] + m * und[0] + am * (c.pr - und[0]);
                        let pred_g = ov[1] + m * und[1] + am * (c.pg - und[1]);
                        let pred_b = ov[2] + m * und[2] + am * (c.pb - und[2]);

                        let err_r = pred_r - tgt[0];
                        let err_g = pred_g - tgt[1];
                        let err_b = pred_b - tgt[2];
                        let mut pix_loss = err_r * err_r + err_g * err_g + err_b * err_b;

                        let mut err_q = 0.0f32;
                        if transparent_mode {
                            let pred_q = m * und[3] - am * und[3];
                            err_q = pred_q - tgt[3];
                            pix_loss += err_q * err_q;
                        }
                        // 与 sdf_refine.wgsl 严格数学等价的 C1 连续亚像素边界带宽平滑正则
                        let in_band = m > 1e-5 && cov > 0.0 && cov < 1.0 && wt > 0.0;
                        if in_band {
                            let c1 = cov * (1.0 - cov);
                            pix_loss += 16.0 * c1 * c1;
                        }
                        acc[5] += (wt * pix_loss) as f64;

                        if in_band {
                            let mut dl_dcov = 2.0
                                * c.alpha
                                * m
                                * (err_r * (c.pr - und[0])
                                    + err_g * (c.pg - und[1])
                                    + err_b * (c.pb - und[2]));
                            if transparent_mode {
                                dl_dcov -= 2.0 * c.alpha * m * err_q * und[3];
                            }
                            dl_dcov += 32.0 * cov * (1.0 - cov) * (1.0 - 2.0 * cov);
                            let dl_dd = wt * dl_dcov * (-1.0 / eps);

                            let d_cx_p = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx + d_xy, c.cy, c.sx, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_cx_m = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx - d_xy, c.cy, c.sx, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_cy_p = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy + d_xy, c.sx, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_cy_m = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy - d_xy, c.sx, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_sx_p = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, sx_p, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_sx_m = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, sx_m, c.sy, c.cos_r, c.sin_r,
                            );
                            let d_sy_p = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, c.sx, sy_p, c.cos_r, c.sin_r,
                            );
                            let d_sy_m = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, c.sx, sy_m, c.cos_r, c.sin_r,
                            );
                            let d_rot_p = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, c.sx, c.sy, cos_p, sin_p,
                            );
                            let d_rot_m = Self::eval_shape_sdf_cs(
                                c.shape_idx, px, py, c.cx, c.cy, c.sx, c.sy, cos_m, sin_m,
                            );

                            let g0 = dl_dd * ((d_cx_p - d_cx_m) / (2.0 * d_xy));
                            let g1 = dl_dd * ((d_cy_p - d_cy_m) / (2.0 * d_xy));
                            let g2 = dl_dd * ((d_sx_p - d_sx_m) / denom_sx);
                            let g3 = dl_dd * ((d_sy_p - d_sy_m) / denom_sy);
                            let g4 = dl_dd * ((d_rot_p - d_rot_m) / (2.0 * d_rot));
                            acc[0] += g0 as f64;
                            acc[1] += g1 as f64;
                            acc[2] += g2 as f64;
                            acc[3] += g3 as f64;
                            acc[4] += g4 as f64;
                        }
                    }
                }

                SdfGradResult {
                    d_cx: acc[0] as f32,
                    d_cy: acc[1] as f32,
                    d_sx: acc[2] as f32,
                    d_sy: acc[3] as f32,
                    d_rot: acc[4] as f32,
                    loss: acc[5] as f32,
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gpu_stats_session(
        gpu: &GpuBackend,
        sess: &GpuCanvasSession,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        aa_eps: f32,
    ) -> Option<Vec<[f64; 10]>> {
        let tile_w = tile[2] - tile[0];
        let tile_h = tile[3] - tile[1];
        let wg_x = tile_w.div_ceil(16);
        let wg_y = tile_h.div_ceil(16);
        let tiles_per_cand = wg_x * wg_y;
        if tiles_per_cand == 0 {
            return None;
        }

        let scratch = sess.scratch.lock().ok()?;
        let bytes_per_cand = (tiles_per_cand as usize) * 10 * std::mem::size_of::<f32>();
        if bytes_per_cand > scratch.out_cap_bytes {
            return None;
        }
        let max_by_mem = (scratch.out_cap_bytes / bytes_per_cand).max(1);
        let roi_cap = if tiles_per_cand > LARGE_ROI_TILE_THRESHOLD {
            LARGE_ROI_CAND_CHUNK
        } else {
            MAX_SESSION_CAND_CHUNK
        };
        let chunk_size = max_by_mem.min(roi_cap).min(scratch.cand_cap_count).max(1);

        Self::upload_tile_context(gpu, &scratch, sess.img_w, tile, under_buf, over_trans_buf);

        let mut results = Vec::with_capacity(cands.len());
        let tpc = tiles_per_cand as usize;
        for chunk in cands.chunks(chunk_size) {
            let num_cands = chunk.len() as u32;
            let uniforms = GpuUniforms {
                img_w: sess.img_w,
                img_h: sess.img_h,
                tile_x0: tile[0],
                tile_y0: tile[1],
                tile_w,
                tile_h,
                num_cands,
                tiles_per_cand,
                aa_eps,
                transparent_mode: if sess.transparent_mode { 1 } else { 0 },
                _pad0: 0,
                _pad1: 0,
            };
            gpu.queue
                .write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uniforms));
            gpu.queue
                .write_buffer(&scratch.c_buf, 0, bytemuck::cast_slice(chunk));

            let out_bytes = (chunk.len() * bytes_per_cand) as u64;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zx-sdf-stats-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("zx-sdf-stats-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gpu.stats_pipeline);
                pass.set_bind_group(0, &scratch.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, num_cands);
            }
            enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.read_buf, 0, out_bytes);
            gpu.queue.submit(Some(enc.finish()));

            let slice = scratch.read_buf.slice(0..out_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            gpu.device.poll(wgpu::Maintain::Wait);
            rx.recv().ok()?.ok()?;

            let mapped = slice.get_mapped_range();
            let partials: &[f32] = bytemuck::cast_slice(&mapped);
            for c in 0..chunk.len() {
                let mut acc = [0.0f64; 10];
                let cand_base = c * tpc * 10;
                for t in 0..tpc {
                    let tb = cand_base + t * 10;
                    for s_idx in 0..10 {
                        acc[s_idx] += partials[tb + s_idx] as f64;
                    }
                }
                results.push(acc);
            }
            drop(mapped);
            scratch.read_buf.unmap();
        }
        Some(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cpu_batch_stats(
        img_w: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Vec<[f64; 10]> {
        let w = img_w as usize;
        let eps = aa_eps.max(1e-3);
        cands
            .par_iter()
            .map(|c| {
                let shape_id = 361360 + c.shape_idx as i32;
                let rot_deg = c.sin_r.atan2(c.cos_r).to_degrees();
                let mut s = [0.0f64; 10];
                for y in tile[1]..tile[3] {
                    let row_off = (y as usize) * w;
                    let py = y as f32 + 0.5;
                    for x in tile[0]..tile[2] {
                        let idx = row_off + (x as usize);
                        let ov = over_trans_buf[idx];
                        let m = ov[3];
                        if m <= 1e-5 {
                            continue;
                        }
                        let sdf = eval_shape_sdf(
                            shape_id,
                            x as f32 + 0.5,
                            py,
                            c.cx,
                            c.cy,
                            c.sx,
                            c.sy,
                            rot_deg,
                        );
                        let cov = (0.5 - sdf / eps).clamp(0.0, 1.0);
                        if cov <= 1e-4 {
                            continue;
                        }
                        let mc = (cov * m) as f64;
                        let wt = weight_buf[idx] as f64;
                        let wm = wt * mc;
                        let wm2 = wm * mc;
                        let und = under_buf[idx];
                        let tgt = target_buf[idx];
                        let dr = (tgt[0] - (ov[0] + m * und[0])) as f64;
                        let dg = (tgt[1] - (ov[1] + m * und[1])) as f64;
                        let db = (tgt[2] - (ov[2] + m * und[2])) as f64;
                        let ur = und[0] as f64;
                        let ug = und[1] as f64;
                        let ub = und[2] as f64;

                        s[0] += wm2;
                        s[1] += wm * dr;
                        s[2] += wm * dg;
                        s[3] += wm * db;
                        let mut ud = ur * dr + ug * dg + ub * db;
                        let mut u2 = ur * ur + ug * ug + ub * ub;
                        if transparent_mode {
                            let uq = und[3] as f64;
                            let dq = (tgt[3] - m * und[3]) as f64;
                            ud += uq * dq;
                            u2 += uq * uq;
                        }
                        s[4] += wm * ud;
                        s[5] += wm2 * ur;
                        s[6] += wm2 * ug;
                        s[7] += wm2 * ub;
                        s[8] += wm2 * u2;
                        s[9] += mc;
                    }
                }
                s
            })
            .collect()
    }

    /// 批量评估一组候选贴纸在指定画布区域内的平滑解析 SDF 4D 加权增益。
    /// 当 GPU 就绪且像素×候选规模足够大时自动走 DX12/Vulkan Compute Shader，否则走同构 Rayon CPU。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_candidates_batch(
        &self,
        img_w: u32,
        img_h: u32,
        tile: [u32; 4], // [x0, y0, x1, y1]
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Vec<f64> {
        if cands.is_empty() {
            return Vec::new();
        }
        let tile_w = tile[2].saturating_sub(tile[0]);
        let tile_h = tile[3].saturating_sub(tile[1]);
        if tile_w == 0 || tile_h == 0 {
            return vec![0.0; cands.len()];
        }

        // 大中面积贴纸批处理（>= 65K 像素-候选对）直接提交 wgpu Compute Shader
        let work_items = (tile_w as usize) * (tile_h as usize) * cands.len();
        if let Some(gpu) = self.gpu.as_ref() {
            if work_items >= 65_536 && cands.len() >= 4 {
                if let Some(res) = Self::dispatch_gpu_batch(
                    gpu,
                    img_w,
                    img_h,
                    tile,
                    cands,
                    target_buf,
                    under_buf,
                    over_trans_buf,
                    weight_buf,
                    transparent_mode,
                    aa_eps,
                ) {
                    return res;
                }
            }
        }

        // 100% 同构的 Rayon 多核 CPU 解析 SDF 评估
        Self::eval_cpu_batch(
            img_w,
            tile,
            cands,
            target_buf,
            under_buf,
            over_trans_buf,
            weight_buf,
            transparent_mode,
            aa_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gpu_batch(
        gpu: &GpuBackend,
        img_w: u32,
        img_h: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Option<Vec<f64>> {
        use wgpu::util::DeviceExt;

        let tile_w = tile[2] - tile[0];
        let tile_h = tile[3] - tile[1];
        let wg_x = tile_w.div_ceil(16);
        let wg_y = tile_h.div_ceil(16);
        let tiles_per_cand = wg_x * wg_y;
        let num_cands = cands.len() as u32;
        if tiles_per_cand == 0 || num_cands > 64 {
            return None;
        }

        let uniforms = GpuUniforms {
            img_w,
            img_h,
            tile_x0: tile[0],
            tile_y0: tile[1],
            tile_w,
            tile_h,
            num_cands,
            tiles_per_cand,
            aa_eps,
            transparent_mode: if transparent_mode { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
        };

        let u_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let c_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cands"),
            contents: bytemuck::cast_slice(cands),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let t_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("target"),
            contents: bytemuck::cast_slice(target_buf),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let und_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("under"),
            contents: bytemuck::cast_slice(under_buf),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ov_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("over"),
            contents: bytemuck::cast_slice(over_trans_buf),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let w_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weight"),
            contents: bytemuck::cast_slice(weight_buf),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_count = (num_cands as usize) * (tiles_per_cand as usize);
        let out_bytes = (out_count * std::mem::size_of::<f32>()) as u64;
        let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("partial_gains"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zx-sdf-bg"),
            layout: &gpu.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: c_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: und_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ov_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zx-sdf-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zx-sdf-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, num_cands);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, out_bytes);
        gpu.queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let mapped = slice.get_mapped_range();
        let partials: &[f32] = bytemuck::cast_slice(&mapped);
        let tpc = tiles_per_cand as usize;
        let mut results = vec![0.0f64; cands.len()];
        for c in 0..cands.len() {
            let mut sum = 0.0f64;
            for t in 0..tpc {
                sum += partials[c * tpc + t] as f64;
            }
            results[c] = sum;
        }
        drop(mapped);
        read_buf.unmap();
        Some(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cpu_batch(
        img_w: u32,
        tile: [u32; 4],
        cands: &[GpuCandidate],
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
        aa_eps: f32,
    ) -> Vec<f64> {
        let w = img_w as usize;
        let eps = aa_eps.max(1e-3);
        cands
            .par_iter()
            .map(|c| {
                let shape_id = 361360 + c.shape_idx as i32;
                let rot_deg = c.sin_r.atan2(c.cos_r).to_degrees();
                let mut total = 0.0f64;
                for y in tile[1]..tile[3] {
                    let row_off = (y as usize) * w;
                    let py = y as f32 + 0.5;
                    for x in tile[0]..tile[2] {
                        let idx = row_off + (x as usize);
                        let ov = over_trans_buf[idx];
                        let m = ov[3];
                        if m <= 1e-5 {
                            continue;
                        }
                        let sdf = eval_shape_sdf(
                            shape_id,
                            x as f32 + 0.5,
                            py,
                            c.cx,
                            c.cy,
                            c.sx,
                            c.sy,
                            rot_deg,
                        );
                        let cov = (0.5 - sdf / eps).clamp(0.0, 1.0);
                        if cov <= 1e-4 {
                            continue;
                        }
                        let am = c.alpha * cov * m;
                        let und = under_buf[idx];
                        let tgt = target_buf[idx];
                        let dr = tgt[0] - (ov[0] + m * und[0]);
                        let dg = tgt[1] - (ov[1] + m * und[1]);
                        let db = tgt[2] - (ov[2] + m * und[2]);
                        let vr = am * (c.pr - und[0]);
                        let vg = am * (c.pg - und[1]);
                        let vb = am * (c.pb - und[2]);
                        let mut g = vr * (2.0 * dr - vr)
                            + vg * (2.0 * dg - vg)
                            + vb * (2.0 * db - vb);
                        if transparent_mode {
                            let dq = tgt[3] - (m * und[3]);
                            let vq = -am * und[3];
                            g += vq * (2.0 * dq - vq);
                        }
                        total += (weight_buf[idx] * g) as f64;
                    }
                }
                total
            })
            .collect()
    }

    /// 对单张贴纸执行 LIVE 风格平滑解析 SDF 批量微调（利用 DX12/Vulkan Compute Shader 或 Rayon 回退）。
    #[allow(clippy::too_many_arguments)]
    pub fn sdf_polish_single_sticker(
        &self,
        s: &mut Sticker,
        scale: f64,
        img_w: u32,
        img_h: u32,
        target_buf: &[[f32; 4]],
        under_buf: &[[f32; 4]],
        over_trans_buf: &[[f32; 4]],
        weight_buf: &[f32],
        transparent_mode: bool,
    ) {
        clamp_sticker(s);
        for &(step, dr) in &[(2.4f64, 2i32), (0.9f64, 1i32)] {
            let mut proposals: Vec<Sticker> = Vec::with_capacity(13);
            proposals.push(s.clone());
            for &(dx, dy) in &[(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                let mut c = s.clone();
                c.position_x += dx;
                c.position_y += dy;
                clamp_sticker(&mut c);
                proposals.push(c);
            }
            for &(dw, dh) in &[(step * 1.4, 0.0), (-step * 1.4, 0.0), (0.0, step * 1.4), (0.0, -step * 1.4)] {
                let mut c = s.clone();
                let (cx, cy) = c.center();
                c.size_x = (c.size_x + dw).max(10.0);
                c.size_y = (c.size_y + dh).max(10.0);
                c.position_x = cx - c.size_x * 0.5;
                c.position_y = cy - c.size_y * 0.5;
                clamp_sticker(&mut c);
                proposals.push(c);
            }
            for &rot_d in &[dr, -dr] {
                let mut c = s.clone();
                c.rotation = (c.rotation + rot_d).rem_euclid(360);
                clamp_sticker(&mut c);
                proposals.push(c);
            }

            let gpu_cands: Vec<GpuCandidate> = proposals
                .iter()
                .map(|p| GpuCandidate::from_sticker(p, scale))
                .collect();

            // 紧凑联合包围盒（覆盖所有候选）
            let mut x0 = img_w;
            let mut y0 = img_h;
            let mut x1 = 0u32;
            let mut y1 = 0u32;
            for gc in &gpu_cands {
                let rad = 0.5 * gc.sx.hypot(gc.sy) + 3.0;
                x0 = x0.min((gc.cx - rad).floor().max(0.0) as u32);
                y0 = y0.min((gc.cy - rad).floor().max(0.0) as u32);
                x1 = x1.max(((gc.cx + rad).ceil() as u32).min(img_w));
                y1 = y1.max(((gc.cy + rad).ceil() as u32).min(img_h));
            }
            if x1 <= x0 || y1 <= y0 {
                break;
            }

            let gains = self.eval_candidates_batch(
                img_w,
                img_h,
                [x0, y0, x1, y1],
                &gpu_cands,
                target_buf,
                under_buf,
                over_trans_buf,
                weight_buf,
                transparent_mode,
                1.25,
            );
            let mut best_i = 0usize;
            let mut best_g = gains[0];
            for (i, &g) in gains.iter().enumerate().skip(1) {
                if g > best_g + 1e-2 {
                    best_g = g;
                    best_i = i;
                }
            }
            if best_i > 0 {
                *s = proposals[best_i].clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zx_core::palette::SHAPE_IDS;

    fn build_pal_tables() -> ([[f32; 3]; 20], [f32; 20]) {
        let mut pal_p = [[0.0f32; 3]; 20];
        let mut pal_p2 = [0.0f32; 20];
        for i in 0..20 {
            pal_p[i] = [
                PALETTE_RGB[i][0] as f32 * CR,
                PALETTE_RGB[i][1] as f32 * CG,
                PALETTE_RGB[i][2] as f32 * CB,
            ];
            pal_p2[i] =
                pal_p[i][0] * pal_p[i][0] + pal_p[i][1] * pal_p[i][1] + pal_p[i][2] * pal_p[i][2];
        }
        (pal_p, pal_p2)
    }

    fn make_synthetic_buffers(
        w: u32,
        h: u32,
        transparent_mode: bool,
    ) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<f32>) {
        let n = (w * h) as usize;
        let mut target = Vec::with_capacity(n);
        let mut under = Vec::with_capacity(n);
        let mut over = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let tr = (35.0 + 180.0 * fx) * CR;
                let tg = (40.0 + 170.0 * fy) * CG;
                let tb = (195.0 - 120.0 * fx) * CB;
                let tq = if transparent_mode { 255.0 * (0.2 + 0.8 * fy) } else { 0.0 };
                target.push([tr, tg, tb, tq]);

                let ur = (25.0 + 40.0 * fy) * CR;
                let ug = (30.0 + 50.0 * fx) * CG;
                let ub = (45.0 + 30.0 * fy) * CB;
                let uq = if transparent_mode { 180.0 } else { 0.0 };
                under.push([ur, ug, ub, uq]);

                let m = if (x + y) % 11 == 0 { 0.65 } else { 1.0 };
                let ov_r = (1.0 - m) * 12.0 * CR;
                let ov_g = (1.0 - m) * 22.0 * CG;
                let ov_b = (1.0 - m) * 40.0 * CB;
                over.push([ov_r, ov_g, ov_b, m]);
                weight.push(1.0 + 0.5 * fx + 0.25 * fy);
            }
        }
        (target, under, over, weight)
    }

    #[test]
    fn test_sufficient_stats_and_solid_selection_all_8_shapes() {
        let acc_gpu = SdfAccelerator::new(false);
        let acc_cpu = SdfAccelerator::new(true);
        let (pal_p, pal_p2) = build_pal_tables();
        let all_pal: Vec<usize> = (0..20).collect();

        let w = 160u32;
        let h = 128u32;

        for transparent_mode in [false, true] {
            let (target, under, over, weight) = make_synthetic_buffers(w, h, transparent_mode);
            let sess = acc_gpu.create_canvas_session(w, h, &target, &weight, transparent_mode);
            assert!(acc_cpu.create_canvas_session(w, h, &target, &weight, transparent_mode).is_none());

            let mut cands = Vec::new();
            for (idx, &sid) in SHAPE_IDS.iter().enumerate() {
                let s = Sticker::new_centered(
                    sid,
                    PALETTE_IDS[idx % 20],
                    48.0 + (idx as f64) * 9.0,
                    44.0 + (idx as f64) * 5.5,
                    58.0,
                    46.0,
                    (idx as i32 * 29 + 13) % 360,
                    100,
                );
                cands.push(GpuCandidate::from_sticker(&s, 1.0));
            }

            let tile = [12, 8, 148, 120];
            let stats_cpu = acc_cpu.eval_batch_sufficient_stats(
                None,
                w,
                h,
                tile,
                &cands,
                &target,
                &under,
                &over,
                &weight,
                transparent_mode,
                1.0,
            );
            let stats_gpu = acc_gpu.eval_batch_sufficient_stats(
                sess.as_ref(),
                w,
                h,
                tile,
                &cands,
                &target,
                &under,
                &over,
                &weight,
                transparent_mode,
                1.0,
            );
            // 当 session 为 None 时也应无缝走 CPU 回退并返回一致统计量
            let stats_none = acc_gpu.eval_batch_sufficient_stats(
                None,
                w,
                h,
                tile,
                &cands,
                &target,
                &under,
                &over,
                &weight,
                transparent_mode,
                1.0,
            );

            assert_eq!(stats_cpu.len(), 8);
            assert_eq!(stats_gpu.len(), 8);
            assert_eq!(stats_none.len(), 8);

            for i in 0..8 {
                for k in 0..10 {
                    let a = stats_cpu[i][k];
                    let b = stats_gpu[i][k];
                    let denom = a.abs().max(b.abs()).max(1.0);
                    let rel = (a - b).abs() / denom;
                    assert!(
                        rel < 1e-4,
                        "shape {i} stat {k} mismatch (trans={transparent_mode}): cpu={a}, gpu={b}, rel={rel}"
                    );
                    assert!((a - stats_none[i][k]).abs() < 1e-9);
                }
            }

            let sel_cpu =
                SdfAccelerator::select_best_solid_from_stats(&stats_cpu, &all_pal, &pal_p, &pal_p2);
            let sel_gpu =
                SdfAccelerator::select_best_solid_from_stats(&stats_gpu, &all_pal, &pal_p, &pal_p2);

            for i in 0..8 {
                assert_eq!(
                    sel_cpu[i].best_paster_id, sel_gpu[i].best_paster_id,
                    "shape {i} best_paster_id mismatch (trans={transparent_mode})"
                );
                let rel_g = (sel_cpu[i].best_gain - sel_gpu[i].best_gain).abs()
                    / sel_cpu[i].best_gain.abs().max(1.0);
                assert!(
                    rel_g < 1e-4,
                    "shape {i} best_gain mismatch: cpu={}, gpu={}, rel={rel_g}",
                    sel_cpu[i].best_gain,
                    sel_gpu[i].best_gain
                );

                // 验证与直接固定颜色 eval_candidates_batch 的数学等价性
                let mut fixed_cand = cands[i];
                let pidx = paster_id_to_index(sel_cpu[i].best_paster_id).unwrap();
                fixed_cand.alpha = 1.0;
                fixed_cand.pr = pal_p[pidx][0];
                fixed_cand.pg = pal_p[pidx][1];
                fixed_cand.pb = pal_p[pidx][2];
                let direct_gain = acc_cpu.eval_candidates_batch(
                    w,
                    h,
                    tile,
                    &[fixed_cand],
                    &target,
                    &under,
                    &over,
                    &weight,
                    transparent_mode,
                    1.0,
                )[0];
                let eq_rel =
                    (sel_cpu[i].best_gain - direct_gain).abs() / direct_gain.abs().max(1.0);
                assert!(
                    eq_rel < 1e-5,
                    "stats quadratic gain != direct gain on shape {i}: stats={}, direct={direct_gain}",
                    sel_cpu[i].best_gain
                );
            }
        }
    }

    #[test]
    fn test_large_roi_chunking_and_local_refresh() {
        let acc_gpu = SdfAccelerator::new(false);
        let acc_cpu = SdfAccelerator::new(true);
        let w = 640u32;
        let h = 480u32;
        let (target, mut under, mut over, weight) = make_synthetic_buffers(w, h, false);
        let sess = acc_gpu.create_canvas_session(w, h, &target, &weight, false);

        // 构造 80 个候选触发大 ROI 自动分片（<= 64 候选/批）
        let cands: Vec<GpuCandidate> = (0..80)
            .map(|i| {
                let sid = SHAPE_IDS[i % 8];
                let s = Sticker::new_centered(
                    sid,
                    PALETTE_IDS[i % 20],
                    160.0 + (i % 10) as f64 * 30.0,
                    120.0 + (i / 10) as f64 * 25.0,
                    70.0,
                    55.0,
                    (i * 19) as i32 % 360,
                    100,
                );
                GpuCandidate::from_sticker(&s, 1.0)
            })
            .collect();

        // 第一次在全 ROI 评估
        let stats_gpu_1 = acc_gpu.eval_batch_sufficient_stats(
            sess.as_ref(),
            w,
            h,
            [0, 0, w, h],
            &cands,
            &target,
            &under,
            &over,
            &weight,
            false,
            1.0,
        );
        let stats_cpu_1 = acc_cpu.eval_batch_sufficient_stats(
            None,
            w,
            h,
            [0, 0, w, h],
            &cands,
            &target,
            &under,
            &over,
            &weight,
            false,
            1.0,
        );
        assert_eq!(stats_gpu_1.len(), 80);
        for i in 0..80 {
            let rel = (stats_cpu_1[i][0] - stats_gpu_1[i][0]).abs()
                / stats_cpu_1[i][0].abs().max(1.0);
            assert!(rel < 1e-4, "chunked sm2 mismatch at {i}: rel={rel}");
        }

        // 局部修改 under/over 后在同一 session 上刷新小 ROI，验证局部上传生效
        for y in 180..240 {
            for x in 240..320 {
                let idx = (y * w + x) as usize;
                under[idx] = [95.0 * CR, 90.0 * CG, 85.0 * CB, 0.0];
                over[idx][3] = 0.5;
            }
        }
        let small_tile = [240, 180, 320, 240];
        let stats_gpu_2 = acc_gpu.eval_batch_sufficient_stats(
            sess.as_ref(),
            w,
            h,
            small_tile,
            &cands[..16],
            &target,
            &under,
            &over,
            &weight,
            false,
            1.0,
        );
        let stats_cpu_2 = acc_cpu.eval_batch_sufficient_stats(
            None,
            w,
            h,
            small_tile,
            &cands[..16],
            &target,
            &under,
            &over,
            &weight,
            false,
            1.0,
        );
        for i in 0..16 {
            for k in 0..10 {
                let a = stats_cpu_2[i][k];
                let b = stats_gpu_2[i][k];
                let rel = (a - b).abs() / a.abs().max(b.abs()).max(1.0);
                assert!(rel < 1e-4, "local refresh mismatch at {i}/{k}: cpu={a}, gpu={b}");
            }
        }
    }

    #[test]
    fn test_sdf_gradients_gpu_cpu_consistency_all_8_shapes() {
        let acc_gpu = SdfAccelerator::new(false);
        let acc_cpu = SdfAccelerator::new(true);
        let w = 160u32;
        let h = 128u32;

        for transparent_mode in [false, true] {
            let (target, under, over, weight) = make_synthetic_buffers(w, h, transparent_mode);
            let sess = acc_gpu.create_canvas_session(w, h, &target, &weight, transparent_mode);

            let mut cands = Vec::new();
            for (idx, &sid) in SHAPE_IDS.iter().enumerate() {
                let s = Sticker::new_centered(
                    sid,
                    PALETTE_IDS[(idx * 3 + 1) % 20],
                    48.0 + (idx as f64) * 9.0,
                    44.0 + (idx as f64) * 5.5,
                    58.0,
                    46.0,
                    (idx as i32 * 29 + 13) % 360,
                    100,
                );
                cands.push(GpuCandidate::from_sticker(&s, 1.0));
            }

            let tile = [12, 8, 148, 120];
            let grads_cpu = acc_cpu.eval_batch_sdf_gradients(
                None,
                w,
                h,
                tile,
                &cands,
                &target,
                &under,
                &over,
                &weight,
                transparent_mode,
                1.8,
                false,
            );
            let grads_gpu = acc_gpu.eval_batch_sdf_gradients(
                sess.as_ref(),
                w,
                h,
                tile,
                &cands,
                &target,
                &under,
                &over,
                &weight,
                transparent_mode,
                1.8,
                false,
            );

            assert_eq!(grads_cpu.len(), 8);
            assert_eq!(grads_gpu.len(), 8);

            for i in 0..8 {
                let c = grads_cpu[i];
                let g = grads_gpu[i];
                let pairs = [
                    ("d_cx", c.d_cx, g.d_cx),
                    ("d_cy", c.d_cy, g.d_cy),
                    ("d_sx", c.d_sx, g.d_sx),
                    ("d_sy", c.d_sy, g.d_sy),
                    ("d_rot", c.d_rot, g.d_rot),
                    ("loss", c.loss, g.loss),
                ];
                for (name, va, vb) in pairs {
                    assert!(
                        va.is_finite() && vb.is_finite(),
                        "non-finite grad on shape {i} {name}: cpu={va}, gpu={vb}"
                    );
                    let denom = va.abs().max(vb.abs()).max(1e-2);
                    let rel = (va - vb).abs() / denom;
                    assert!(
                        rel < 1e-2 || (va - vb).abs() < 1e-1,
                        "shape {i} {name} mismatch (trans={transparent_mode}): cpu={va}, gpu={vb}, rel={rel}"
                    );
                }
            }

            // 测试 upload_layer_context + skip_ctx_upload = true 与 skip_ctx_upload = false 完全一致
            if let Some(s_ref) = sess.as_ref() {
                assert!(acc_gpu.upload_layer_context(s_ref, tile, &under, &over));
                let grads_cached = acc_gpu.eval_batch_sdf_gradients(
                    Some(s_ref),
                    w,
                    h,
                    tile,
                    &cands,
                    &[],
                    &[],
                    &[],
                    &[],
                    transparent_mode,
                    1.8,
                    true,
                );
                assert_eq!(grads_cached.len(), 8);
                for i in 0..8 {
                    let a = grads_gpu[i];
                    let b = grads_cached[i];
                    assert!((a.d_cx - b.d_cx).abs() < 1e-3);
                    assert!((a.d_cy - b.d_cy).abs() < 1e-3);
                    assert!((a.d_sx - b.d_sx).abs() < 1e-3);
                    assert!((a.d_sy - b.d_sy).abs() < 1e-3);
                    assert!((a.d_rot - b.d_rot).abs() < 1e-3);
                    assert!((a.loss - b.loss).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn test_sdf_gradients_descent_direction() {
        let acc = SdfAccelerator::new(false);
        let w = 128u32;
        let h = 128u32;
        let n = (w * h) as usize;
        let tile = [16, 16, 112, 112];

        // 构造真实目标图：中心在 (66.5, 62.5)、尺寸 (54, 38)、旋转 24° 的椭圆/矩形/三角形/星形
        for &sid in &[
            SHAPE_IDS[0],
            SHAPE_IDS[1],
            SHAPE_IDS[2],
            SHAPE_IDS[6],
            SHAPE_IDS[7],
        ] {
            let pid_idx = 2usize; // 朱红
            let pr = PALETTE_RGB[pid_idx][0] as f32 * CR;
            let pg = PALETTE_RGB[pid_idx][1] as f32 * CG;
            let pb = PALETTE_RGB[pid_idx][2] as f32 * CB;
            let under_rgb = [235.0 * CR, 235.0 * CG, 235.0 * CB, 0.0];

            let mut target = vec![[0.0f32; 4]; n];
            let under = vec![under_rgb; n];
            let over = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
            let weight = vec![1.0f32; n];

            let eps = 2.0f32;
            for y in 0..h {
                for x in 0..w {
                    let d = eval_shape_sdf(
                        sid,
                        x as f32 + 0.5,
                        y as f32 + 0.5,
                        66.5,
                        62.5,
                        54.0,
                        38.0,
                        24.0,
                    );
                    let cov = (0.5 - d / eps).clamp(0.0, 1.0);
                    target[(y * w + x) as usize] = [
                        under_rgb[0] + cov * (pr - under_rgb[0]),
                        under_rgb[1] + cov * (pg - under_rgb[1]),
                        under_rgb[2] + cov * (pb - under_rgb[2]),
                        0.0,
                    ];
                }
            }

            let sess = acc.create_canvas_session(w, h, &target, &weight, false);
            // 从有偏差的初始猜测出发，沿着负梯度更新应严格降低 loss
            let mut cx = 63.0f32;
            let mut cy = 65.5f32;
            let mut sx = 49.0f32;
            let mut sy = 42.0f32;
            let mut rot_deg = 17.0f32;

            let make_cand = |cx: f32, cy: f32, sx: f32, sy: f32, rot_deg: f32| {
                let rad = rot_deg.to_radians();
                GpuCandidate {
                    cx,
                    cy,
                    sx,
                    sy,
                    cos_r: rad.cos(),
                    sin_r: rad.sin(),
                    shape_idx: shape_id_to_index(sid).unwrap() as u32,
                    alpha: 1.0,
                    pr,
                    pg,
                    pb,
                    _pad: 0.0,
                }
            };

            let init_res = acc.eval_batch_sdf_gradients(
                sess.as_ref(),
                w,
                h,
                tile,
                &[make_cand(cx, cy, sx, sy, rot_deg)],
                &target,
                &under,
                &over,
                &weight,
                false,
                eps,
                false,
            )[0];

            // 归一化步长沿负梯度走几步
            let mut cur_loss = init_res.loss;
            for step in 0..8 {
                let g = acc.eval_batch_sdf_gradients(
                    sess.as_ref(),
                    w,
                    h,
                    tile,
                    &[make_cand(cx, cy, sx, sy, rot_deg)],
                    &target,
                    &under,
                    &over,
                    &weight,
                    false,
                    eps,
                    step > 0 && sess.is_some(),
                )[0];
                let g_norm = (g.d_cx * g.d_cx
                    + g.d_cy * g.d_cy
                    + g.d_sx * g.d_sx
                    + g.d_sy * g.d_sy
                    + g.d_rot * g.d_rot)
                    .sqrt()
                    .max(1e-6);
                let lr = 0.6f32;
                cx -= lr * g.d_cx / g_norm;
                cy -= lr * g.d_cy / g_norm;
                sx = (sx - lr * g.d_sx / g_norm).max(10.0);
                sy = (sy - lr * g.d_sy / g_norm).max(10.0);
                rot_deg -= lr * 1.5 * g.d_rot / g_norm;
                cur_loss = g.loss;
            }
            let final_res = acc.eval_batch_sdf_gradients(
                sess.as_ref(),
                w,
                h,
                tile,
                &[make_cand(cx, cy, sx, sy, rot_deg)],
                &target,
                &under,
                &over,
                &weight,
                false,
                eps,
                sess.is_some(),
            )[0];
            assert!(
                final_res.loss < init_res.loss * 0.65 && final_res.loss < cur_loss + 1e-2,
                "gradient descent failed to reduce loss for shape {sid}: init={}, final={}",
                init_res.loss,
                final_res.loss
            );
        }
    }

    #[test]
    fn test_sdf_gradients_strict_sub1e4_and_bandwidth_reg() {
        let acc_gpu = SdfAccelerator::new(false);
        let acc_cpu = SdfAccelerator::new(true);
        let w = 160u32;
        let h = 128u32;
        let (target, under, over, weight) = make_synthetic_buffers(w, h, false);
        let sess = acc_gpu.create_canvas_session(w, h, &target, &weight, false);
        let cands: Vec<GpuCandidate> = [SHAPE_IDS[0], SHAPE_IDS[2], SHAPE_IDS[4], SHAPE_IDS[5]]
            .iter()
            .enumerate()
            .map(|(idx, &sid)| {
                let s = Sticker::new_centered(
                    sid,
                    PALETTE_IDS[(idx * 4 + 2) % 20],
                    58.0 + (idx as f64) * 11.0,
                    50.0 + (idx as f64) * 6.0,
                    62.0,
                    44.0,
                    (idx as i32 * 23 + 11) % 360,
                    100,
                );
                GpuCandidate::from_sticker(&s, 1.0)
            })
            .collect();
        let tile = [12, 8, 148, 120];
        let g_cpu = acc_cpu.eval_batch_sdf_gradients(
            None, w, h, tile, &cands, &target, &under, &over, &weight, false, 1.8, false,
        );
        let g_gpu = acc_gpu.eval_batch_sdf_gradients(
            sess.as_ref(), w, h, tile, &cands, &target, &under, &over, &weight, false, 1.8, false,
        );
        for (i, (c, g)) in g_cpu.iter().zip(g_gpu.iter()).enumerate() {
            // IEEE-754 f32 抵消误差下限：当某分量因对称抵消远小于总梯度模长（< 0.5% * ||g||）时，
            // GPU FMA 与 CPU 非 FMA 在未抵消积分上的 1e-6 舍入会在除以小净值后被放大至 ~1e-4。
            let grad_scale = (c.d_cx * c.d_cx
                + c.d_cy * c.d_cy
                + c.d_sx * c.d_sx
                + c.d_sy * c.d_sy)
                .sqrt();
            for (name, va, vb) in [
                ("d_cx", c.d_cx, g.d_cx),
                ("d_cy", c.d_cy, g.d_cy),
                ("d_sx", c.d_sx, g.d_sx),
                ("d_sy", c.d_sy, g.d_sy),
                ("d_rot", c.d_rot, g.d_rot),
                ("loss", c.loss, g.loss),
            ] {
                let floor = if name == "loss" {
                    1.0
                } else {
                    (grad_scale * 5e-3).max(1.0)
                };
                let denom = va.abs().max(vb.abs()).max(floor);
                let rel = (va - vb).abs() / denom;
                assert!(
                    rel < 1e-4,
                    "shape {i} {name} CPU/GPU rel={rel} >= 1e-4 (cpu={va}, gpu={vb}, denom={denom})"
                );
            }
        }
    }
}

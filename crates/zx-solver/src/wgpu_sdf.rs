//! 跨 N卡 / A卡 / Intel 核显 `wgpu` DX12/Vulkan Compute Shader 解析 SDF 联合精修加速引擎，
//! 以及 100% 同构的 `rayon` CPU 多核回退实现（支持 `--cpu-only` 强制回退）。

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use zx_core::palette::{
    clamp_sticker, eval_shape_sdf, paster_id_to_index, shape_id_to_index, Sticker, PALETTE_RGB,
};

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
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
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

        let info = GpuDeviceInfo {
            name: ad_info.name,
            backend: format!("{:?}", ad_info.backend),
            device_type: format!("{:?}", ad_info.device_type),
            available: true,
        };

        Some((
            GpuBackend {
                device,
                queue,
                pipeline,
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

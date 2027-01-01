//! 《诛仙绘境》矢量几何分解、共享罩色层、跨显卡 `wgpu` LIVE-SDF 联合精修与主求解引擎。

pub mod glaze;
pub mod pipeline;
pub mod smooth_engine;
pub mod vector_decomp;
pub mod wgpu_sdf;

pub use glaze::{insert_shared_canonical_glazes, insert_shared_skin_glaze};
pub use pipeline::{ArtisanEngine, QualityPreset, SolveOptions, SolveProgress};
pub use smooth_engine::{solve_smooth_engine, SmoothEngineConfig, SmoothEngineOutput};
pub use vector_decomp::{
    compute_layer_quota, decompose_cel_draft, douglas_peucker, enforce_paired_carve_joint_bounds,
    euclidean_distance_transform_sq, extract_l0_background_and_ornaments, fit_angular_polygon_chain,
    fit_g1_ellipse_chain, moore_boundary_trace, seed_curved_lineart_arcs, seed_feature_rois,
    shape_angularity_weight, smooth_trimask_morphological_close, LayerQuota,
};
pub use wgpu_sdf::{
    enumerate_gpu_devices, BatchEvalResult, GpuCandidate, GpuCanvasSession, GpuDeviceInfo,
    SdfAccelerator, SdfGradResult,
};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use zx_core::codec::verify_v1;
    use zx_core::codec::BlueprintDoc;
    use zx_core::palette::SHAPE_STAR;
    use zx_vision::DraftOptions;

    #[test]
    fn test_edt_and_contour_tools() {
        let mut mask = vec![false; 20 * 20];
        for y in 4..16 {
            for x in 4..16 {
                mask[y * 20 + x] = true;
            }
        }
        let edt = euclidean_distance_transform_sq(&mask, 20, 20);
        // 中心 (10,10) 距边界应 >= 5px (d^2 >= 25)
        assert!(edt[10 * 20 + 10] >= 25.0, "center edt^2 = {}", edt[10 * 20 + 10]);
        let contour = moore_boundary_trace(&mask, 20, 20);
        assert!(contour.len() >= 16);
        let dp = douglas_peucker(&contour, 1.5);
        assert!(dp.len() <= 8);
    }

    #[test]
    fn test_layer_quota_and_low_budget_scaling() {
        let q400 = compute_layer_quota(400, true, true);
        assert!(q400.l0_cap <= 48);
        assert!((180..=220).contains(&q400.l1_l3_cap));
        assert!((48..=72).contains(&q400.paired_carve_cap));
        assert!((40..=60).contains(&q400.roi_reserve));
        assert_eq!(
            q400.l0_cap + q400.l1_l3_cap + q400.paired_carve_cap + q400.roi_reserve + q400.residual_cap,
            400
        );

        let q400_trans = compute_layer_quota(400, false, true);
        assert_eq!(q400_trans.l0_cap, 0);

        let q24 = compute_layer_quota(24, true, true);
        assert!(q24.roi_reserve >= 3 && q24.roi_reserve <= 6);
        assert!(q24.l0_cap <= 4);
        assert!(
            q24.l0_cap + q24.l1_l3_cap + q24.paired_carve_cap + q24.roi_reserve + q24.residual_cap
                == 24
        );
    }

    #[test]
    fn test_g1_ellipse_and_angular_polygon_decomp() {
        use zx_core::palette::{SHAPE_ELLIPSE, SHAPE_RECT, SHAPE_TRIANGLE};
        use zx_vision::{SolverMode, TriMask};
        // 弯曲月牙掩码 -> G¹ 椭圆链仅产出 SHAPE_ELLIPSE
        let w = 80usize;
        let h = 80usize;
        let mut data = vec![0u8; w * h];
        let mut m_in = 0usize;
        for y in 0..h {
            for x in 0..w {
                let d1 = ((x as f64 - 40.0).powi(2) + (y as f64 - 40.0).powi(2)).sqrt();
                let d2 = ((x as f64 - 50.0).powi(2) + (y as f64 - 40.0).powi(2)).sqrt();
                if d1 <= 30.0 && d2 >= 18.0 {
                    data[y * w + x] = 1;
                    m_in += 1;
                }
            }
        }
        let tm = TriMask { x0: 100, y0: 100, w, h, data, m_in_count: m_in };
        let mut uncov: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
        let g1 = fit_g1_ellipse_chain(&tm, &mut uncov, 364341, 6, 4.2, &[], SolverMode::SmoothVector);
        assert!(!g1.is_empty());
        assert!(g1.iter().all(|s| s.shape_id == SHAPE_ELLIPSE));

        // 锐利直角三角掩码 -> 折纸多边形分解产出锐角多边形
        let mut tdata = vec![0u8; w * h];
        let mut tm_in = 0usize;
        for y in 12..68 {
            let max_x = 12 + (y - 12);
            for x in 12..=max_x {
                tdata[y * w + x] = 1;
                tm_in += 1;
            }
        }
        let ttm = TriMask { x0: 200, y0: 200, w, h, data: tdata, m_in_count: tm_in };
        let mut tuncov: Vec<bool> = ttm.data.iter().map(|&v| v == 1).collect();
        let ang_prims = fit_angular_polygon_chain(&ttm, &mut tuncov, 364335, 4, 4.5, &[], 0.85, SolverMode::FineCarve);
        assert!(!ang_prims.is_empty());
        assert!(ang_prims.iter().any(|s| matches!(s.shape_id, SHAPE_TRIANGLE | SHAPE_RECT | 361364 | 361365)));
    }

    #[test]
    fn test_curved_lineart_arcs_avoid_rect_on_curves() {
        use zx_core::palette::{SHAPE_ELLIPSE, SHAPE_RECT};
        let mut img = RgbaImage::from_pixel(320, 240, Rgba([245, 248, 252, 255]));
        // 画一条弯曲深色圆弧线（无直角折边）
        for deg in 20..160 {
            let rad = (deg as f64).to_radians();
            for r in [68.0, 69.5, 71.0] {
                let x = (160.0 + r * rad.cos()).round() as u32;
                let y = (140.0 - r * rad.sin()).round() as u32;
                if x < 320 && y < 240 {
                    img.put_pixel(x, y, Rgba([28, 32, 36, 255]));
                }
            }
        }
        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = zx_vision::BgMode::Keep;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        let plan = zx_vision::plan_depth_order(&draft);
        let arcs = seed_curved_lineart_arcs(&draft, &plan, 12, false);
        for a in &arcs {
            if a.meta.role == "paired_carve_ellipse" {
                assert_eq!(a.sticker.shape_id, SHAPE_ELLIPSE);
                assert_ne!(a.sticker.shape_id, SHAPE_RECT);
            }
        }
    }

    #[test]
    fn test_gpu_and_cpu_sdf_consistency() {
        let acc_gpu = SdfAccelerator::new(false);
        let acc_cpu = SdfAccelerator::new(true);
        let w = 128u32;
        let h = 128u32;
        let n = (w * h) as usize;
        let target = vec![[120.0f32, 80.0, 60.0, 0.0]; n];
        let under = vec![[20.0f32, 20.0, 20.0, 0.0]; n];
        let over = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
        let weight = vec![1.0f32; n];

        // 覆盖全部 8 种官方几何体并触发真实 GPU Compute Shader 派发 (>= 65536 work items)
        let mut cands = Vec::new();
        for i in 0..8 {
            let s = zx_core::palette::Sticker::new_centered(
                361360 + i as i32,
                364335,
                64.0 + i as f64,
                64.0,
                52.0,
                44.0,
                17 * i as i32,
                100,
            );
            cands.push(GpuCandidate::from_sticker(&s, 1.0));
        }

        let g_cpu = acc_cpu.eval_candidates_batch(w, h, [0, 0, w, h], &cands, &target, &under, &over, &weight, false, 1.0);
        let g_gpu = acc_gpu.eval_candidates_batch(w, h, [0, 0, w, h], &cands, &target, &under, &over, &weight, false, 1.0);
        assert_eq!(g_cpu.len(), g_gpu.len());
        for (idx, (a, b)) in g_cpu.iter().zip(g_gpu.iter()).enumerate() {
            let rel = (a - b).abs() / a.abs().max(1.0);
            assert!(rel < 0.03, "GPU vs CPU SDF mismatch on shape {idx}: gpu={b}, cpu={a}");
        }
    }

    #[test]
    fn test_end_to_end_artisan_pipeline_cpu_fallback() {
        let mut img = RgbaImage::from_pixel(320, 240, Rgba([255, 255, 255, 255]));
        for y in 25..215 {
            for x in 65..255 {
                img.put_pixel(x, y, Rgba([22, 74, 118, 255]));
            }
        }
        for y in 55..140 {
            for x in 115..205 {
                img.put_pixel(x, y, Rgba([242, 224, 218, 255]));
            }
        }
        for y in 85..102 {
            for x in 135..152 {
                img.put_pixel(x, y, Rgba([30, 88, 175, 255]));
            }
            for x in 170..187 {
                img.put_pixel(x, y, Rgba([30, 88, 175, 255]));
            }
        }

        let engine = ArtisanEngine::new(true);
        let draft = engine.compile_cel_draft(&img, &DraftOptions::default()).unwrap();
        let mut opts = SolveOptions::default();
        opts.preset = QualityPreset::Lean;
        opts.cpu_only = true;
        opts.sdf_rounds_override = Some(1);
        opts.max_layers = 60;

        let proj = engine.generate_blueprint(&draft, &opts, |_| {}).unwrap();
        assert!(!proj.stickers.is_empty());
        assert!(proj.stickers.len() <= 60);
        assert!(proj.stickers.iter().all(|s| s.shape_id != SHAPE_STAR));
        assert!(
            proj.stickers.iter().all(|s| s.transparency == 100),
            "default mode must output 100% pure solid layers"
        );
        let doc = BlueprintDoc::from_stickers(proj.stickers.clone());
        verify_v1(&doc, true).unwrap();
    }

    #[test]
    fn test_pure_solid_and_minimal_fallback() {
        // 极简全白画布：验证兜底保留 >= 1 层合法贴纸且全实色
        let img = RgbaImage::from_pixel(160, 120, Rgba([250, 250, 250, 255]));
        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = zx_vision::BgMode::Keep;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        let mut opts = SolveOptions::default();
        opts.preset = QualityPreset::Lean;
        opts.cpu_only = true;
        let proj = engine.generate_blueprint(&draft, &opts, |_| {}).unwrap();
        assert!(!proj.stickers.is_empty(), "must retain >= 1 fallback sticker");
        assert!(proj.stickers.iter().all(|s| s.transparency == 100));
        verify_v1(&BlueprintDoc::from_stickers(proj.stickers), true).unwrap();
    }

    #[test]
    fn test_paired_carve_joint_boundary_guard() {
        use zx_core::palette::{Sticker, CANVAS_HF, CANVAS_WF, SHAPE_RECT};
        let mut s1 = Sticker::new_centered(SHAPE_RECT, 364343, 1277.0, 480.0, 14.0, 40.0, 0, 100);
        let mut s2 = Sticker::new_centered(SHAPE_RECT, 364341, 1279.0, 480.0, 14.0, 40.0, 0, 100);
        // 旋转 90 度使得法向沿 X 轴
        s1.rotation = 90;
        s2.rotation = 90;
        let ok = enforce_paired_carve_joint_bounds(&mut s1, &mut s2, 1.5);
        assert!(ok, "joint boundary guard near right edge must succeed");
        let (c1x, c1y) = s1.center();
        let (c2x, c2y) = s2.center();
        let dist = (c2x - c1x).hypot(c2y - c1y);
        assert!(dist >= 1.5, "offset must not be collapsed, got {dist}");
        assert!(!s1.is_outside() && !s2.is_outside());
        assert!(s1.position_x + s1.size_x <= CANVAS_WF && s2.position_y + s2.size_y <= CANVAS_HF);
    }

    #[test]
    fn test_fine_carve_origami_and_refine_region() {
        let mut img = RgbaImage::from_pixel(320, 240, Rgba([245, 248, 252, 255]));
        // 折纸锐利三角形
        for y in 40..200 {
            let t = (y - 40) as f32 / 160.0;
            let hw = (t * 70.0) as i32;
            for x in (120 - hw)..=(120 + hw) {
                img.put_pixel(x as u32, y as u32, Rgba([25, 75, 130, 255]));
            }
        }
        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.solver_mode = zx_vision::SolverMode::FineCarve;
        dopts.compose.bg_mode = zx_vision::BgMode::Keep;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        let mut sopts = SolveOptions::default();
        sopts.solver_mode = zx_vision::SolverMode::FineCarve;
        sopts.preset = QualityPreset::Lean;
        sopts.cpu_only = true;
        let mut proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
        assert!(proj.stickers.iter().all(|s| s.transparency == 100));
        let touched = engine
            .refine_region(&mut proj, &draft.canvas_rgba, [300, 120, 700, 820], &sopts)
            .unwrap();
        assert!(touched <= 6);
        assert!(proj.stickers.iter().all(|s| s.transparency == 100));
        verify_v1(&BlueprintDoc::from_stickers(proj.stickers), true).unwrap();
    }

    #[test]
    #[ignore]
    fn bench_real_images_visual_audit() {
        use std::path::Path;
        use std::time::Instant;
        use zx_core::renderer::{
            composite_checkerboard, composite_on_color, compute_rmse_psnr, render_rgba,
        };

        let out_dir = Path::new(r"C:\Users\34535\.gemini\antigravity\brain\afa48be1-484b-496a-8fa3-022fbc164eab\scratch\visual_audit");
        let _ = std::fs::create_dir_all(out_dir);

        let engine = ArtisanEngine::new(false);
        println!("GPU Info: {:?}", engine.gpu_info());

        let cases = [
            (
                "origami_furina",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798552588723_d619d6e9.jpg",
            ),
            (
                "cel_closeup_furina",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798550418242_4cb56b46.jpg",
            ),
        ];

        for (tag, img_path) in cases {
            let img = image::open(img_path).unwrap().to_rgba8();
            let t0 = Instant::now();
            let draft = engine.compile_cel_draft(&img, &DraftOptions::default()).unwrap();
            let t_draft = t0.elapsed().as_secs_f64();
            draft.cel_preview_rgba.save(out_dir.join(format!("{tag}_cel_draft.png"))).unwrap();
            println!(
                "[{tag}] draft={t_draft:.2}s regions={} matting={} face={:?} lineart_pid={}",
                draft.regions.len(),
                draft.matting_method,
                draft.face,
                draft.lineart_paster_id
            );

            let t1 = Instant::now();
            let mut opts = SolveOptions::default();
            opts.preset = QualityPreset::Artisan;
            opts.project_name = tag.to_string();
            let mut proj = engine.generate_blueprint(&draft, &opts, |_| {}).unwrap();
            let t_solve = t1.elapsed().as_secs_f64();

            let rend = render_rgba(&proj.stickers, None, 2);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let rend_d = composite_checkerboard(&rend, 20);
            let (rmse, psnr) = compute_rmse_psnr(&orig_w, &rend_w);
            let stars = proj.stickers.iter().filter(|s| s.shape_id == SHAPE_STAR).count();
            let out_cnt = proj.stickers.iter().filter(|s| s.is_outside()).count();

            let hair_base_cnt = proj.layer_meta.iter().filter(|m| m.color_slot == zx_core::ColorSlot::HairBase).count();
            let hair_shadow_cnt = proj.layer_meta.iter().filter(|m| m.color_slot == zx_core::ColorSlot::HairShadow).count();
            let outfit_cnt = proj.layer_meta.iter().filter(|m| m.color_slot == zx_core::ColorSlot::OutfitMain).count();

            rend_w.save(out_dir.join(format!("{tag}_artisan_white.png"))).unwrap();
            rend_d.save(out_dir.join(format!("{tag}_artisan_dark.png"))).unwrap();

            // 4× 脸部/眼睛/微笑特写对比（左：原图，右：蓝图渲染）
            if let Some(face) = &draft.face {
                let bx0 = face.face_box[0].saturating_sub(25).min(1240);
                let by0 = face.face_box[1].saturating_sub(25).min(920);
                let bx1 = (face.face_box[2] + 25).min(1280).max(bx0 + 40);
                let by1 = (face.face_box[3] + 25).min(960).max(by0 + 40);
                let cw = (bx1 - bx0).min(1280 - bx0);
                let ch = (by1 - by0).min(960 - by0);
                let orig_crop = image::imageops::crop_imm(&orig_w, bx0, by0, cw, ch).to_image();
                let rend_crop = image::imageops::crop_imm(&rend_w, bx0, by0, cw, ch).to_image();
                let scale = 4u32.min((1600 / cw.max(1)).max(2));
                let ow = cw * scale;
                let oh = ch * scale;
                let o_up = image::imageops::resize(&orig_crop, ow, oh, image::imageops::FilterType::Nearest);
                let r_up = image::imageops::resize(&rend_crop, ow, oh, image::imageops::FilterType::Nearest);
                let mut cmp = image::RgbImage::from_pixel(ow * 2 + 8, oh, image::Rgb([32, 32, 38]));
                image::imageops::overlay(&mut cmp, &o_up, 0, 0);
                image::imageops::overlay(&mut cmp, &r_up, (ow + 8) as i64, 0);
                cmp.save(out_dir.join(format!("{tag}_artisan_4x.png"))).unwrap();
            }

            if tag == "cel_closeup_furina" {
                let changed = zx_core::apply_color_slot_remap(&mut proj, &zx_core::ColorSlot::HairBase, 354530);
                let rec_rend = composite_checkerboard(&render_rgba(&proj.stickers, None, 2), 20);
                rec_rend.save(out_dir.join("fix4_cel_recolor_pink.png")).unwrap();
                println!("  [FIX4 recolor] hair_base changed={changed} (hair_base={hair_base_cnt}, hair_shadow={hair_shadow_cnt}, outfit={outfit_cnt})");
            }

            println!(
                "[{tag}] DONE solve={t_solve:.2}s layers={} rmse={rmse:.2} psnr={psnr:.2}dB hair_base={hair_base_cnt} outfit={outfit_cnt} stars={stars} outside={out_cnt}",
                proj.stickers.len()
            );
        }

        // FIX2: polka_dots on origami Furina
        {
            let img = image::open(cases[0].1).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.template_kind = zx_core::TemplateKind::PolkaDots;
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.preset = QualityPreset::Artisan;
            sopts.template_kind = zx_core::TemplateKind::PolkaDots;
            let proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
            let rend = composite_on_color(&render_rgba(&proj.stickers, None, 2), [255, 255, 255]);
            rend.save(out_dir.join("fix2_origami_polka_dots.png")).unwrap();
            println!("[FIX2 polka_dots] layers={} outside={}", proj.stickers.len(), proj.stickers.iter().filter(|s| s.is_outside()).count());
        }

        // FIX3: polaroid on cel closeup Furina
        {
            let img = image::open(cases[1].1).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.template_kind = zx_core::TemplateKind::Polaroid;
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.preset = QualityPreset::Artisan;
            sopts.template_kind = zx_core::TemplateKind::Polaroid;
            let proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
            let rend = composite_on_color(&render_rgba(&proj.stickers, None, 2), [255, 255, 255]);
            rend.save(out_dir.join("fix3_cel_polaroid.png")).unwrap();
            println!("[FIX3 polaroid] layers={} fg_bbox={:?} outside={}", proj.stickers.len(), draft.fg_bbox, proj.stickers.iter().filter(|s| s.is_outside()).count());
        }

        // FIX5: origami lean (148L)
        {
            let img = image::open(cases[0].1).unwrap().to_rgba8();
            let draft = engine.compile_cel_draft(&img, &DraftOptions::default()).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.preset = QualityPreset::Lean;
            let proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
            let rend = render_rgba(&proj.stickers, None, 2);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let (rmse, psnr) = compute_rmse_psnr(&orig_w, &rend_w);
            rend_w.save(out_dir.join("fix5_origami_lean.png")).unwrap();
            println!("[FIX5 origami_lean] layers={} rmse={rmse:.2} psnr={psnr:.2}dB", proj.stickers.len());
        }
    }

    #[test]
    #[ignore]
    fn bench_smooth_r1_full_audit() {
        use std::path::Path;
        use std::time::Instant;
        use zx_core::palette::{DieCutBorderKind, SHAPE_HEART, SHAPE_STAR};
        use zx_core::renderer::{
            composite_checkerboard, composite_on_color, compute_rmse_psnr, render_rgba,
        };
        use zx_vision::{BgMode, SolverMode};

        let out_dir = Path::new(r"C:\Users\34535\.gemini\antigravity\brain\af871c92-4f1b-4cf3-a595-dd120e96f3fe\scratch\audit_r1");
        let _ = std::fs::create_dir_all(out_dir);

        let engine = ArtisanEngine::new(false);
        println!("GPU Info: {:?}", engine.gpu_info());

        let cat_path = r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg";
        let chibi_path = r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618601595_21ad9f66.jpg";
        let cel_path = r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798550418242_4cb56b46.jpg";

        let compute_subj_psnr = |fg_mask: &[u8], a: &image::RgbImage, b: &image::RgbImage| -> f64 {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for (&m, (pa, pb)) in fg_mask.iter().zip(a.pixels().zip(b.pixels())) {
                if m < 128 { continue; }
                let dr = pa.0[0] as f64 - pb.0[0] as f64;
                let dg = pa.0[1] as f64 - pb.0[1] as f64;
                let db = pa.0[2] as f64 - pb.0[2] as f64;
                sum += dr * dr + dg * dg + db * db;
                cnt += 1;
            }
            let mse = sum / (3.0 * cnt.max(1) as f64);
            if mse < 1e-9 { 99.0 } else { 10.0 * ((255.0 * 255.0) / mse).log10() }
        };

        let save_4x = |tag: &str, draft: &zx_vision::CelDraft, orig_w: &image::RgbImage, rend_w: &image::RgbImage| {
            if let Some(face) = &draft.face {
                let bx0 = face.face_box[0].saturating_sub(24).min(1230);
                let by0 = face.face_box[1].saturating_sub(24).min(910);
                let bx1 = (face.face_box[2] + 24).min(1280).max(bx0 + 48);
                let by1 = (face.face_box[3] + 24).min(960).max(by0 + 48);
                let cw = (bx1 - bx0).min(1280 - bx0);
                let ch = (by1 - by0).min(960 - by0);
                let scale = 4u32.min((1200 / cw.max(1)).max(2));
                let ow = cw * scale;
                let oh = ch * scale;
                let o_up = image::imageops::resize(&image::imageops::crop_imm(orig_w, bx0, by0, cw, ch).to_image(), ow, oh, image::imageops::FilterType::Nearest);
                let r_up = image::imageops::resize(&image::imageops::crop_imm(rend_w, bx0, by0, cw, ch).to_image(), ow, oh, image::imageops::FilterType::Nearest);
                let mut cmp = image::RgbImage::from_pixel(ow * 2 + 8, oh, image::Rgb([30, 30, 36]));
                image::imageops::overlay(&mut cmp, &o_up, 0, 0);
                image::imageops::overlay(&mut cmp, &r_up, (ow + 8) as i64, 0);
                cmp.save(out_dir.join(format!("{tag}_4x.png"))).unwrap();
            }
        };

        // 1. 猫耳白发红瞳蓝图标杆图
        {
            let img = image::open(cat_path).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.solver_mode = SolverMode::SmoothVector;
            dopts.compose.bg_mode = BgMode::Transparent;
            dopts.compose.layout = zx_vision::LayoutMode::Center;
            dopts.compose.right_margin = 0.0;
            let t0 = Instant::now();
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            draft.cel_preview_rgba.save(out_dir.join("cat_draft.png")).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.solver_mode = SolverMode::SmoothVector;
            sopts.outline_width = 3.2;
            let proj = engine.generate_blueprint(&draft, &sopts, |p| {
                println!("  [CAT] {} L={} psnr={:.2} | {}", p.stage, p.layers, p.psnr, p.message);
            }).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let rend = render_rgba(&proj.stickers, None, 2);
            let rend_d = composite_checkerboard(&rend, 20);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let draft_w = composite_on_color(&draft.cel_preview_rgba, [255, 255, 255]);
            let (_, psnr_orig) = compute_rmse_psnr(&orig_w, &rend_w);
            let (_, psnr_cel) = compute_rmse_psnr(&draft_w, &rend_w);
            let psnr_subj = compute_subj_psnr(&draft.fg_mask, &orig_w, &rend_w);
            let hearts = proj.stickers.iter().filter(|s| s.shape_id == SHAPE_HEART).count();
            let stars = proj.stickers.iter().filter(|s| s.shape_id == SHAPE_STAR).count();
            let skin_glazes = proj.layer_meta.iter().filter(|m| m.role == "shared_skin_glaze").count();
            rend_d.save(out_dir.join("cat_dark.png")).unwrap();
            rend_w.save(out_dir.join("cat_white.png")).unwrap();
            save_4x("cat", &draft, &orig_w, &rend_w);
            println!(
                "[CAT_EAR trans] time={dt:.2}s matting={} layers={} (hearts={hearts}, stars={stars}, skin_glaze={skin_glazes}) psnr_orig={psnr_orig:.2}dB psnr_subj={psnr_subj:.2}dB psnr_cel={psnr_cel:.2}dB regions={}",
                draft.matting_method, proj.stickers.len(), draft.regions.len()
            );
        }

        // 2. Q版芙宁娜形态 A
        {
            let img = image::open(chibi_path).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.solver_mode = SolverMode::SmoothVector;
            dopts.compose.bg_mode = BgMode::Keep;
            dopts.compose.layout = zx_vision::LayoutMode::Fit;
            dopts.compose.right_margin = 0.0;
            let t0 = Instant::now();
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            draft.cel_preview_rgba.save(out_dir.join("chibi_A_draft.png")).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.solver_mode = SolverMode::SmoothVector;
            sopts.outline_width = 3.2;
            let proj = engine.generate_blueprint(&draft, &sopts, |p| {
                println!("  [CHIBI_A] {} L={} psnr={:.2} | {}", p.stage, p.layers, p.psnr, p.message);
            }).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let rend = render_rgba(&proj.stickers, None, 2);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let draft_w = composite_on_color(&draft.cel_preview_rgba, [255, 255, 255]);
            let (_, psnr_orig) = compute_rmse_psnr(&orig_w, &rend_w);
            let (_, psnr_cel) = compute_rmse_psnr(&draft_w, &rend_w);
            let hearts = proj.stickers.iter().filter(|s| s.shape_id == SHAPE_HEART).count();
            let stars = proj.stickers.iter().filter(|s| s.shape_id == SHAPE_STAR).count();
            rend_w.save(out_dir.join("chibi_A_render.png")).unwrap();
            save_4x("chibi_A", &draft, &orig_w, &rend_w);
            println!(
                "[CHIBI_A keep] time={dt:.2}s layers={} (stars={stars}, hearts={hearts}) psnr_orig={psnr_orig:.2}dB psnr_cel={psnr_cel:.2}dB regions={}",
                proj.stickers.len(), draft.regions.len()
            );
        }

        // 3. Q版芙宁娜形态 B
        {
            let img = image::open(chibi_path).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.solver_mode = SolverMode::SmoothVector;
            dopts.compose.bg_mode = BgMode::Transparent;
            let t0 = Instant::now();
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            draft.cel_preview_rgba.save(out_dir.join("chibi_B_draft.png")).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.solver_mode = SolverMode::SmoothVector;
            sopts.die_cut_border = DieCutBorderKind::White;
            sopts.outline_width = 3.2;
            let proj = engine.generate_blueprint(&draft, &sopts, |p| {
                println!("  [CHIBI_B] {} L={} psnr={:.2} | {}", p.stage, p.layers, p.psnr, p.message);
            }).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let rend = render_rgba(&proj.stickers, None, 2);
            let rend_d = composite_checkerboard(&rend, 20);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let draft_w = composite_on_color(&draft.cel_preview_rgba, [255, 255, 255]);
            let (_, psnr_orig) = compute_rmse_psnr(&orig_w, &rend_w);
            let (_, psnr_cel) = compute_rmse_psnr(&draft_w, &rend_w);
            let psnr_subj = compute_subj_psnr(&draft.fg_mask, &orig_w, &rend_w);
            rend_d.save(out_dir.join("chibi_B_dark.png")).unwrap();
            rend_w.save(out_dir.join("chibi_B_white.png")).unwrap();
            save_4x("chibi_B", &draft, &orig_w, &rend_w);
            println!(
                "[CHIBI_B trans+white] time={dt:.2}s matting={} layers={} psnr_orig={psnr_orig:.2}dB psnr_subj={psnr_subj:.2}dB psnr_cel={psnr_cel:.2}dB regions={}",
                draft.matting_method, proj.stickers.len(), draft.regions.len()
            );
        }

        // 4. 赛璐璐芙宁娜
        {
            let img = image::open(cel_path).unwrap().to_rgba8();
            let mut dopts = DraftOptions::default();
            dopts.solver_mode = SolverMode::SmoothVector;
            let t0 = Instant::now();
            let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
            let mut sopts = SolveOptions::default();
            sopts.solver_mode = SolverMode::SmoothVector;
            sopts.die_cut_border = DieCutBorderKind::DoubleAccentWhite;
            sopts.outline_width = 3.2;
            let proj = engine.generate_blueprint(&draft, &sopts, |p| {
                println!("  [CEL] {} L={} psnr={:.2} | {}", p.stage, p.layers, p.psnr, p.message);
            }).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let rend = render_rgba(&proj.stickers, None, 2);
            let rend_d = composite_checkerboard(&rend, 20);
            let rend_w = composite_on_color(&rend, [255, 255, 255]);
            let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let draft_w = composite_on_color(&draft.cel_preview_rgba, [255, 255, 255]);
            let (_, psnr_orig) = compute_rmse_psnr(&orig_w, &rend_w);
            let (_, psnr_cel) = compute_rmse_psnr(&draft_w, &rend_w);
            let psnr_subj = compute_subj_psnr(&draft.fg_mask, &orig_w, &rend_w);
            rend_d.save(out_dir.join("cel_double_dark.png")).unwrap();
            rend_w.save(out_dir.join("cel_double_white.png")).unwrap();
            save_4x("cel_double", &draft, &orig_w, &rend_w);
            println!(
                "[CEL double] time={dt:.2}s matting={} layers={} psnr_orig={psnr_orig:.2}dB psnr_subj={psnr_subj:.2}dB psnr_cel={psnr_cel:.2}dB",
                draft.matting_method, proj.stickers.len()
            );
        }
    }

    #[test]
    fn test_seed_feature_rois_low_budget_fair_and_no_vertical_mouth_carve() {
        use zx_core::palette::{SemanticGroup, PALETTE_RGB};
        use zx_vision::{plan_depth_order, FaceFeatures, SolverMode};

        // 构造带左右眼 + 张开红嘴 + 陡峭竖线嘴的合成人脸图，校验低预算公平分配及竖直白条禁发
        let skin = PALETTE_RGB[16];
        let dark = PALETTE_RGB[19];
        let white = PALETTE_RGB[17];
        let red = PALETTE_RGB[0];
        let blue = PALETTE_RGB[10];
        let mut img = RgbaImage::from_pixel(1280, 960, Rgba([255, 255, 255, 0]));
        for y in 240..720 {
            for x in 420..860 {
                let dx = (x as f64 - 640.0) / 210.0;
                let dy = (y as f64 - 480.0) / 230.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgba([skin[0], skin[1], skin[2], 255]));
                }
            }
        }
        // 左眼 / 右眼（含眼白、虹膜、高光与上睫毛）
        for &ecx in &[550i32, 730i32] {
            for y in 390..465 {
                for x in (ecx - 42)..(ecx + 42) {
                    let dx = (x - ecx) as f64 / 38.0;
                    let dy = (y - 430) as f64 / 26.0;
                    if dx * dx + dy * dy <= 1.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([white[0], white[1], white[2], 255]));
                    }
                    if ((x - ecx) as f64 / 20.0).powi(2) + ((y - 430) as f64 / 22.0).powi(2) <= 1.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([blue[0], blue[1], blue[2], 255]));
                    }
                    if ((x - ecx + 6) as f64 / 5.0).powi(2) + ((y - 422) as f64 / 5.0).powi(2) <= 1.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([white[0], white[1], white[2], 255]));
                    }
                    if y <= 406 && dx.abs() <= 0.95 {
                        img.put_pixel(x as u32, y as u32, Rgba([dark[0], dark[1], dark[2], 255]));
                    }
                }
            }
        }
        // 张开红嘴 + 唇线（fill_pts >= 18，严禁发射竖直白条 roi_mouth_carve）
        for y in 555..605 {
            for x in 595..685 {
                let dx = (x - 640) as f64 / 36.0;
                let dy = (y - 580) as f64 / 18.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x as u32, y as u32, Rgba([red[0], red[1], red[2], 255]));
                }
                if (y == 562 || y == 563) && (x as i32 - 640).abs() <= 34 {
                    img.put_pixel(x as u32, y as u32, Rgba([dark[0], dark[1], dark[2], 255]));
                }
            }
        }

        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = zx_vision::BgMode::Transparent;
        dopts.compose.layout = zx_vision::LayoutMode::Center;
        dopts.compose.right_margin = 0.0;
        let mut draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        draft.face = Some(FaceFeatures {
            face_box: [420, 240, 860, 720],
            left_eye: Some([505, 385, 595, 470]),
            right_eye: Some([685, 385, 775, 470]),
            mouth_box: Some([585, 548, 695, 612]),
            nose_pt: None,
            eye_tilt_deg: 0.0,
            source: "unit_test".into(),
        });
        let plan = plan_depth_order(&draft);

        // 1) 低预算 max_layers = 3 / 6 时左眼不得独占，左右眼和嘴均需公平分得贴纸
        let min_rois = seed_feature_rois(&draft, &plan, 3, SolverMode::SmoothVector);
        assert_eq!(min_rois.len(), 3);
        assert_eq!(min_rois.iter().filter(|l| l.meta.id.contains("left_eye")).count(), 1);
        assert_eq!(min_rois.iter().filter(|l| l.meta.id.contains("right_eye")).count(), 1);
        assert_eq!(min_rois.iter().filter(|l| l.meta.id.contains("mouth")).count(), 1);

        let low_rois = seed_feature_rois(&draft, &plan, 6, SolverMode::SmoothVector);
        assert!(low_rois.len() <= 6);
        let left_cnt = low_rois.iter().filter(|l| l.meta.id.contains("left_eye")).count();
        let right_cnt = low_rois.iter().filter(|l| l.meta.id.contains("right_eye")).count();
        let mouth_cnt = low_rois.iter().filter(|l| l.meta.id.contains("mouth")).count();
        assert!(left_cnt <= 3, "left_eye monopolized low budget: {left_cnt}");
        assert!(right_cnt >= 2, "right_eye starved under low budget: {right_cnt}");
        assert!(mouth_cnt >= 1, "mouth starved under low budget: {mouth_cnt}");

        // 2) 全预算下：张嘴不得发出 roi_mouth_carve 竖直白条，且禁止发出向下切睫毛的 roi_eyelash_carve
        let full_rois = seed_feature_rois(&draft, &plan, 40, SolverMode::SmoothVector);
        assert!(
            full_rois.iter().all(|l| l.meta.role != "roi_mouth_carve"),
            "open mouth must not emit roi_mouth_carve"
        );
        assert!(
            full_rois.iter().all(|l| l.meta.role != "roi_eyelash_carve"),
            "eyelash must not emit downward roi_eyelash_carve"
        );
        for l in full_rois.iter().filter(|l| l.meta.role == "roi_mouth") {
            assert!(
                l.sticker.size_x <= 110.0 * 1.15,
                "mouth sticker exceeded mouth_box width: {}",
                l.sticker.size_x
            );
            assert_eq!(l.meta.group, SemanticGroup::FaceLineart);
        }
    }

    #[test]
    fn test_morphological_close_and_macro_completeness() {
        // 验证 smooth_trimask_morphological_close 能闭合 3x3 内部小孔洞并清理 1px 毛刺
        let w = 24usize;
        let h = 24usize;
        let mut data = vec![0u8; w * h];
        for y in 4..20 {
            for x in 4..20 {
                data[y * w + x] = 1;
            }
        }
        // 内部 2x2 针孔 + 角落孤立 1px 毛刺
        data[11 * w + 11] = 0;
        data[11 * w + 12] = 0;
        data[12 * w + 11] = 0;
        data[12 * w + 12] = 0;
        data[0 * w + 0] = 1;

        let mut tm = zx_vision::TriMask {
            x0: 0,
            y0: 0,
            w,
            h,
            data,
            m_in_count: 16 * 16 - 3,
        };
        smooth_trimask_morphological_close(&mut tm);
        assert_eq!(tm.data[11 * w + 11], 1, "interior pinhole should close");
        assert_eq!(tm.data[12 * w + 12], 1, "interior pinhole should close");
        assert_eq!(tm.data[0], 0, "isolated corner spike should prune");
    }

    #[test]
    fn test_residual_split_z_order_and_refine_region_and_cpu_only() {
        use zx_core::palette::{ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, PALETTE_IDS, PALETTE_RGB};
        use zx_core::templates::TemplateKind;
        use zx_vision::FaceFeatures;

        // 构造纯实色双大块测试画布（上方大块天蓝 + 中心人脸双眼），验证：
        // 1) cpu_only: true 严格完成生成且所有五官位于主体上层（不被残差/补面压底）；
        // 2) refine_region 在零高误差纯色块上不塞入冗余贴纸。
        let sky = PALETTE_RGB[10];
        let skin = PALETTE_RGB[16];
        let dark = PALETTE_RGB[19];
        let mut img = RgbaImage::from_pixel(1280, 960, Rgba([sky[0], sky[1], sky[2], 255]));
        for y in 300..660 {
            for x in 460..820 {
                img.put_pixel(x, y, Rgba([skin[0], skin[1], skin[2], 255]));
            }
        }
        for &ecx in &[560u32, 720u32] {
            for y in 420..455 {
                for x in (ecx - 24)..(ecx + 24) {
                    img.put_pixel(x, y, Rgba([dark[0], dark[1], dark[2], 255]));
                }
            }
        }

        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = zx_vision::BgMode::Keep;
        dopts.compose.layout = zx_vision::LayoutMode::Fit;
        dopts.compose.right_margin = 0.0;
        let mut draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        draft.face = Some(FaceFeatures {
            face_box: [460, 300, 820, 660],
            left_eye: Some([530, 415, 590, 460]),
            right_eye: Some([690, 415, 750, 460]),
            mouth_box: None,
            nose_pt: None,
            eye_tilt_deg: 0.0,
            source: "unit_test".into(),
        });

        let mut sopts = SolveOptions::default();
        sopts.preset = QualityPreset::Lean;
        sopts.template_kind = TemplateKind::Transparent;
        sopts.cpu_only = true;
        sopts.max_layers = 48;
        let proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
        assert!((1..=48).contains(&proj.stickers.len()));

        // 验证五官微件（roi_eyelash/roi_sclera/roi_iris/roi_pupil/roi_highlight）整体不压在 FaceBase / Outfit 之下
        let first_eye_idx = proj
            .layer_meta
            .iter()
            .position(|m| m.role == "roi_highlight" || m.role == "roi_iris" || m.role == "roi_eyelash");
        let last_non_roi_body = proj
            .layer_meta
            .iter()
            .rposition(|m| {
                !m.role.starts_with("roi_")
                    && m.group != SemanticGroup::Frame
                    && m.group != SemanticGroup::Eyes
                    && m.group != SemanticGroup::FaceLineart
            });
        if let (Some(fe), Some(lb)) = (first_eye_idx, last_non_roi_body) {
            assert!(fe > lb, "facial widget ({fe}) must sit above body/residual fill ({lb})");
        }

        // 构造 0 残差的纯天蓝画布调用 refine_region，验证不塞入冗余层
        let solid_img = RgbaImage::from_pixel(1280, 960, Rgba([sky[0], sky[1], sky[2], 255]));
        let mut s_bg = Sticker::new_centered(zx_core::palette::SHAPE_RECT, PALETTE_IDS[10], 640.0, 480.0, 1280.0, 960.0, 0, 100);
        s_bg.transparency = 100;
        let mut clean_proj = zx_core::palette::BlueprintProject::new("clean", vec![s_bg]);
        clean_proj.layer_meta = vec![SemanticLayerMeta {
            id: "layer_000".into(),
            name: "底板".into(),
            group: SemanticGroup::Outfit,
            color_slot: ColorSlot::OutfitMain,
            visible: true,
            locked: false,
            is_glaze: false,
            role: "l1_seed".into(),
        }];
        let added = engine
            .refine_region(&mut clean_proj, &solid_img, [200, 200, 600, 600], &sopts)
            .unwrap();
        assert_eq!(added, 0, "refine_region must not add redundant layers on zero-residual ROI");
        assert_eq!(clean_proj.stickers.len(), 1);
    }

    #[test]
    fn test_smooth_engine_invariants_and_strict_face_gating() {
        use zx_core::palette::{PALETTE_IDS, PALETTE_RGB, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_STAR};
        use zx_vision::{BgMode, SolverMode};

        // 1. 构造含 1280×960 眼罩（暖调桃肤 [245, 208, 185] + 纯黑眼罩 + 金属银盘）：
        //    必须验证 verified_eye_count == 0，不生成星/心形，且金属银不发 364329 灰绿！
        let warm_skin = [245u8, 208, 185];
        let hair = PALETTE_RGB[17];
        let blindfold = PALETTE_RGB[19];
        let mut gojo_syn = RgbaImage::from_pixel(1280, 960, Rgba([24, 38, 66, 255]));
        for y in 240..720 {
            for x in 460..820 {
                gojo_syn.put_pixel(x, y, Rgba([warm_skin[0], warm_skin[1], warm_skin[2], 255]));
            }
        }
        // 顶部白发
        for y in 160..340 {
            for x in 440..840 {
                gojo_syn.put_pixel(x, y, Rgba([hair[0], hair[1], hair[2], 255]));
            }
        }
        // 横贯双眼的纯黑眼罩（严禁伪造眼白/瞳孔）
        for y in 360..465 {
            for x in 455..825 {
                gojo_syn.put_pixel(x, y, Rgba([blindfold[0], blindfold[1], blindfold[2], 255]));
            }
        }
        // 底部中性银灰金属区（严禁误映射成 5 灰绿 364329）
        for y in 740..900 {
            for x in 480..800 {
                gojo_syn.put_pixel(x, y, Rgba([180, 185, 190, 255]));
            }
        }

        for &cap in &[1usize, 8, 24, 64] {
            let cfg = SmoothEngineConfig {
                solver_mode: SolverMode::SmoothVector,
                preset: QualityPreset::Lean,
                bg_mode: BgMode::Keep,
                max_layers: cap,
                seed: 77,
                allow_polish: cap >= 8,
                ..Default::default()
            };
            let out = solve_smooth_engine(&gojo_syn, None, &cfg, None);
            assert!(
                (1..=cap).contains(&out.stickers.len()),
                "layer count {} out of 1..={}",
                out.stickers.len(),
                cap
            );
            assert_eq!(out.verified_eye_count, 0, "blindfold must never hallucinate open eyes");
            assert!(out.protected_indices.is_empty(), "must never force locked bullseyes");
            assert!(
                out.stickers.iter().all(|s| s.shape_id != SHAPE_STAR && s.shape_id != SHAPE_HEART),
                "general solver must not emit star or heart speckles"
            );
            assert!(
                out.stickers.iter().all(|s| s.paster_id != PALETTE_IDS[5]),
                "neutral silver/warm skin/navy scene must not leak 364329 sage green"
            );
            let doc = BlueprintDoc::from_stickers(out.stickers.clone());
            verify_v1(&doc, true).expect("smooth_engine output must pass V1 strictly");
        }

        // 2. 无特征实心纯黑椭圆 (`smooth_img`) & `><` 闭眼斜线：必须拒收 (verified_eye_count == 0)
        let mut smooth_img = RgbaImage::from_pixel(1280, 960, Rgba([24, 38, 66, 255]));
        for y in 260..700 {
            for x in 440..840 {
                smooth_img.put_pixel(x, y, Rgba([warm_skin[0], warm_skin[1], warm_skin[2], 255]));
            }
        }
        for &ecx in &[550i32, 730i32] {
            for y in 410..465 {
                for x in (ecx - 28)..=(ecx + 28) {
                    if ((x - ecx) as f64 / 28.0).powi(2) + ((y - 437) as f64 / 26.0).powi(2) <= 1.0 {
                        smooth_img.put_pixel(x as u32, y as u32, Rgba([22, 26, 30, 255]));
                    }
                }
            }
        }
        let out_smooth = solve_smooth_engine(
            &smooth_img,
            None,
            &SmoothEngineConfig {
                preset: QualityPreset::Lean,
                bg_mode: BgMode::Keep,
                max_layers: 24,
                ..Default::default()
            },
            None,
        );
        assert_eq!(out_smooth.verified_eye_count, 0, "featureless dark ellipses must return verified_eye_count=0");

        let mut closed_img = RgbaImage::from_pixel(1280, 960, Rgba([24, 38, 66, 255]));
        for y in 260..700 {
            for x in 440..840 {
                closed_img.put_pixel(x, y, Rgba([warm_skin[0], warm_skin[1], warm_skin[2], 255]));
            }
        }
        // `>` 和 `<` 闭眼斜线
        for t in -18i32..=18 {
            let y = (440 + t) as u32;
            let xl = (540 + 18 - t.abs()) as u32;
            let xr = (740 - 18 + t.abs()) as u32;
            for dx in 0..4 {
                closed_img.put_pixel(xl + dx, y, Rgba([24, 28, 32, 255]));
                closed_img.put_pixel(xr + dx, y, Rgba([24, 28, 32, 255]));
            }
        }
        let out_closed = solve_smooth_engine(
            &closed_img,
            None,
            &SmoothEngineConfig {
                preset: QualityPreset::Lean,
                bg_mode: BgMode::Keep,
                max_layers: 24,
                ..Default::default()
            },
            None,
        );
        assert_eq!(out_closed.verified_eye_count, 0, "closed >< strokes must return verified_eye_count=0");

        // 3. 构造透明背景真实睁大眼（白眼白 + 蓝虹膜 + 黑瞳孔 + 亮高光）：应通过 1280×960 实测
        let mut trans_syn = RgbaImage::from_pixel(1280, 960, Rgba([0, 0, 0, 0]));
        for y in 260..700 {
            for x in 440..840 {
                trans_syn.put_pixel(x, y, Rgba([248, 214, 198, 255]));
            }
        }
        let blue = PALETTE_RGB[10];
        for &ecx in &[550i32, 730i32] {
            let ecy = 440i32;
            for y in (ecy - 34)..=(ecy + 34) {
                for x in (ecx - 54)..=(ecx + 54) {
                    let dx = (x - ecx) as f64 / 52.0;
                    let dy = (y - ecy) as f64 / 30.0;
                    if dx * dx + dy * dy <= 1.0 {
                        trans_syn.put_pixel(x as u32, y as u32, Rgba([246, 250, 248, 255]));
                    }
                    let d_ir = ((x - ecx) as f64).hypot((y - ecy) as f64);
                    if d_ir <= 24.0 {
                        trans_syn.put_pixel(x as u32, y as u32, Rgba([blue[0], blue[1], blue[2], 255]));
                    }
                    if d_ir <= 11.0 {
                        trans_syn.put_pixel(x as u32, y as u32, Rgba([24, 28, 32, 255]));
                    }
                    if ((x - (ecx - 7)) as f64).hypot((y - (ecy - 7)) as f64) <= 5.0 {
                        trans_syn.put_pixel(x as u32, y as u32, Rgba([255, 255, 255, 255]));
                    }
                }
            }
        }
        let cfg_trans = SmoothEngineConfig {
            solver_mode: SolverMode::SmoothVector,
            preset: QualityPreset::Lean,
            bg_mode: BgMode::Transparent,
            max_layers: 36,
            seed: 99,
            allow_polish: true,
            ..Default::default()
        };
        let out_t = solve_smooth_engine(&trans_syn, None, &cfg_trans, None);
        assert_eq!(out_t.verified_eye_count, 2, "open eyes must verify cleanly");
        assert!(out_t.stickers.iter().all(|s| s.transparency == 100));
        assert!(out_t.stickers.iter().all(|s| s.size_x >= 10.0 && s.size_y >= 10.0));
        assert!(out_t.stickers.iter().any(|s| s.shape_id == SHAPE_ELLIPSE));
        let doc_t = BlueprintDoc::from_stickers(out_t.stickers);
        verify_v1(&doc_t, true).expect("transparent smooth_engine output must pass V1");

        // 4. 高密碎片 + 小比例人脸 (640x480)：验证 Lean 156 层预算下 roi_highlight 不被背景碎片饿死
        let mut clutter_img = RgbaImage::from_pixel(640, 480, Rgba([245, 240, 248, 255]));
        let c_cols = [
            Rgba([239, 175, 173, 255]),
            Rgba([195, 86, 145, 255]),
            Rgba([87, 195, 194, 255]),
            Rgba([252, 211, 55, 255]),
            Rgba([20, 74, 116, 255]),
        ];
        for idx in 0..120u32 {
            let gx = (idx % 15) * 40 + 15;
            let gy = (idx / 15) * 56 + 15;
            if (240..400).contains(&gx) && (160..340).contains(&gy) {
                continue;
            }
            let col = c_cols[(idx as usize) % c_cols.len()];
            for dy in 0..18 {
                for dx in 0..18 {
                    if dx + dy < 22 {
                        clutter_img.put_pixel((gx + dx).min(639), (gy + dy).min(479), col);
                    }
                }
            }
        }
        for y in 170..330 {
            for x in 250..390 {
                clutter_img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
            }
        }
        for y in 190..300 {
            for x in 275..365 {
                clutter_img.put_pixel(x, y, Rgba([244, 224, 214, 255]));
            }
        }
        for &(ex0, ex1) in &[(288u32, 308u32), (332u32, 352u32)] {
            for y in 220..242 {
                for x in ex0..ex1 {
                    clutter_img.put_pixel(x, y, Rgba([28, 82, 168, 255]));
                }
            }
            for y in 224..230 {
                for x in (ex0 + 4)..(ex0 + 10) {
                    clutter_img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                }
            }
        }
        let eng_c = ArtisanEngine::new(true);
        let mut dopts_c = DraftOptions::default();
        dopts_c.compose.bg_mode = BgMode::Keep;
        dopts_c.compose.layout = zx_vision::LayoutMode::Fit;
        dopts_c.compose.right_margin = 0.0;
        let draft_c = eng_c.compile_cel_draft(&clutter_img, &dopts_c).unwrap();
        let out_c = solve_smooth_engine(
            &draft_c.canvas_rgba,
            Some(&draft_c),
            &SmoothEngineConfig {
                solver_mode: SolverMode::SmoothVector,
                preset: QualityPreset::Lean,
                bg_mode: BgMode::Keep,
                max_layers: 156,
                seed: 20250401,
                allow_polish: true,
            },
            None,
        );
        assert!(
            out_c.stickers.len() <= 156 && !out_c.stickers.is_empty(),
            "clutter smooth_engine budget violation: {}",
            out_c.stickers.len()
        );
        assert_eq!(
            out_c.verified_eye_count, 2,
            "clutter portrait must verify both eyes (got {}, draft_face={:?})",
            out_c.verified_eye_count,
            draft_c.face.as_ref().map(|f| (f.left_eye, f.right_eye))
        );
        assert!(
            !out_c.highlight_indices.is_empty(),
            "clutter portrait under 156 budget must preserve eye highlights (hi={:?})",
            out_c.highlight_indices
        );
    }

    #[test]
    fn test_master_tone_stack_and_solid_only_and_face_gating() {
        use zx_core::audit::{audit_blueprint, AuditStatus};
        use zx_core::palette::{SHAPE_HEART, SHAPE_STAR};
        use zx_core::renderer::render_rgba;
        use zx_vision::BgMode;

        // 构造 640×480 浅桃白肌角色（RGB(238,224,220) = 17 象牙白(100) + 0 樱粉(32) 混色目标）+ 睁眼 + 微笑唇弧
        let mut img = RgbaImage::from_pixel(640, 480, Rgba([24, 52, 92, 255]));
        // 头发
        for y in 40..440 {
            for x in 140..500 {
                img.put_pixel(x, y, Rgba([212, 238, 234, 255]));
            }
        }
        // 浅桃白肌脸部
        for y in 110..350 {
            for x in 210..430 {
                img.put_pixel(x, y, Rgba([238, 224, 220, 255]));
            }
        }
        // 双眼（眼白 + 蓝虹膜 + 黑瞳孔 + 高光）
        for &ecx in &[270i32, 370i32] {
            let ecy = 200i32;
            for y in (ecy - 16)..=(ecy + 16) {
                for x in (ecx - 26)..=(ecx + 26) {
                    if ((x - ecx) as f64 / 24.0).powi(2) + ((y - ecy) as f64 / 14.0).powi(2) <= 1.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([248, 250, 250, 255]));
                    }
                    let d = ((x - ecx) as f64).hypot((y - ecy) as f64);
                    if d <= 11.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([30, 88, 175, 255]));
                    }
                    if d <= 5.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([22, 26, 30, 255]));
                    }
                    if ((x - (ecx - 3)) as f64).hypot((y - (ecy - 3)) as f64) <= 2.5 {
                        img.put_pixel(x as u32, y as u32, Rgba([255, 255, 255, 255]));
                    }
                }
            }
        }
        // 微笑唇弧
        for x in 295i32..=345i32 {
            let dx = (x - 320) as f64 / 25.0;
            let y_m = (284.0 + 4.0 * (1.0 - dx * dx)).round() as u32;
            for dy in 0..3 {
                img.put_pixel(x as u32, y_m + dy, Rgba([32, 28, 30, 255]));
            }
        }

        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = BgMode::Keep;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();

        // 1. Master 默认开启 tone_stack（SameShapeColorStack），无 solid_only 时允许合法混色栈且通过 audit_blueprint
        let mut opts_master = SolveOptions {
            preset: QualityPreset::Master,
            cpu_only: true,
            max_layers: 140,
            sdf_rounds_override: Some(1),
            ..Default::default()
        };
        assert!(opts_master.effective_tone_stack());
        let proj_ts = engine.generate_blueprint(&draft, &opts_master, |_| {}).unwrap();
        assert!(proj_ts.stickers.iter().all(|s| s.shape_id != SHAPE_STAR && s.shape_id != SHAPE_HEART));
        assert!(
            proj_ts.layer_meta.iter().any(|m| m.role == "tone_stack"),
            "Master default tone_stack should upgrade matching large blocks via fit_tones"
        );
        let rend = render_rgba(&proj_ts.stickers, None, 1);
        let report = audit_blueprint(&proj_ts.stickers, Some(&rend));
        assert!(report.ready_to_export);
        let purity = report.items.iter().find(|i| i.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Pass, "tone_stack must pass aesthetic_purity audit: {}", purity.summary);
        verify_v1(&BlueprintDoc::from_stickers(proj_ts.stickers), true).unwrap();

        // 2. Master + solid_only = true 必须严格保持 100% 纯实色
        opts_master.solid_only = true;
        assert!(!opts_master.effective_tone_stack());
        let proj_solid = engine.generate_blueprint(&draft, &opts_master, |_| {}).unwrap();
        assert!(proj_solid.stickers.iter().all(|s| s.transparency == 100));
        assert!(proj_solid.stickers.iter().all(|s| s.shape_id != SHAPE_STAR && s.shape_id != SHAPE_HEART));
        verify_v1(&BlueprintDoc::from_stickers(proj_solid.stickers), true).unwrap();
    }

    #[test]
    fn test_p0_p1_transparent_no_early_stop_no_face_rect_and_face_base() {
        use zx_core::palette::{ColorSlot, SemanticGroup, SHAPE_RECT};
        use zx_core::TemplateKind;
        use zx_vision::{BgMode, SolverMode};

        // 构造纯白底（透明抠图背景）+ 白色/淡蓝发冠 + 浅桃肌脸部（含下颌/颈侧阴影）+ 睁大眼 + 微笑唇
        let mut img = RgbaImage::from_pixel(640, 480, Rgba([255, 255, 255, 255]));
        // 发轮廓（不规则凹凸边缘，容易在 transparent 模式触碰 1.5% 边界溢流）
        for y in 40..440 {
            for x in 140..500 {
                let dx = (x as f64 - 320.0) / 170.0;
                let dy = (y as f64 - 240.0) / 195.0;
                let wave = 0.08 * ((y as f64) * 0.08).sin();
                if dx * dx + dy * dy <= 0.92 + wave {
                    img.put_pixel(x, y, Rgba([230, 236, 242, 255]));
                }
            }
        }
        // 外圈发影细轮廓（辅助抠图连通闭环与细节）
        for y in 120..360 {
            for x in 180..460 {
                let dx = (x as f64 - 320.0) / 120.0;
                let dy = (y as f64 - 240.0) / 115.0;
                if dx * dx + dy * dy <= 1.0 && (x + y) % 13 == 0 {
                    img.put_pixel(x, y, Rgba([130, 148, 172, 255]));
                }
            }
        }
        // 浅桃白肌脸盘 + 下颌微暗阴影
        for y in 135..345 {
            for x in 225..415 {
                let dx = (x as f64 - 320.0) / 92.0;
                let dy = (y as f64 - 240.0) / 102.0;
                if dx * dx + dy * dy <= 1.0 {
                    let col = if y >= 312 {
                        Rgba([220, 198, 192, 255])
                    } else {
                        Rgba([244, 224, 218, 255])
                    };
                    img.put_pixel(x, y, col);
                }
            }
        }
        // 双眼（睁开）+ 微笑小唇
        for &ecx in &[276i32, 364i32] {
            let ecy = 218i32;
            for y in (ecy - 14)..=(ecy + 14) {
                for x in (ecx - 22)..=(ecx + 22) {
                    if ((x - ecx) as f64 / 20.0).powi(2) + ((y - ecy) as f64 / 12.0).powi(2) <= 1.0 {
                        img.put_pixel(x as u32, y as u32, Rgba([248, 250, 252, 255]));
                    }
                    let d = ((x - ecx) as f64).hypot((y - ecy) as f64);
                    if d <= 9.5 {
                        img.put_pixel(x as u32, y as u32, Rgba([30, 92, 178, 255]));
                    }
                    if d <= 4.5 {
                        img.put_pixel(x as u32, y as u32, Rgba([22, 24, 28, 255]));
                    }
                    if ((x - (ecx - 3)) as f64).hypot((y - (ecy - 3)) as f64) <= 2.2 {
                        img.put_pixel(x as u32, y as u32, Rgba([255, 255, 255, 255]));
                    }
                }
            }
        }
        for x in 302i32..=338i32 {
            let dx = (x - 320) as f64 / 18.0;
            let y_m = (288.0 + 3.5 * (1.0 - dx * dx)).round() as u32;
            for dy in 0..3 {
                img.put_pixel(x as u32, y_m + dy, Rgba([206, 98, 108, 255]));
            }
        }

        let engine = ArtisanEngine::new(true);
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = BgMode::Transparent;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
        assert!(draft.face.is_some(), "synthetic face must be detected");
        let fbox = draft.face.as_ref().unwrap().face_box;

        // 1. P0 验证：Transparent + Lean (top_k=2) 绝不在 9 层早停，且面部严禁 SHAPE_RECT
        let out_lean = solve_smooth_engine(
            &draft.canvas_rgba,
            Some(&draft),
            &SmoothEngineConfig {
                solver_mode: SolverMode::SmoothVector,
                preset: QualityPreset::Lean,
                bg_mode: BgMode::Transparent,
                max_layers: 120,
                seed: 20250401,
                allow_polish: true,
            },
            None,
        );
        assert!(
            out_lean.stickers.len() >= 36,
            "Transparent Lean mode should not early-stop at ~9 layers (got {})",
            out_lean.stickers.len()
        );
        for (idx, s) in out_lean.stickers.iter().enumerate() {
            if s.shape_id == SHAPE_RECT && s.size_x * s.size_y < 0.45 * 1280.0 * 960.0 {
                let (cx, cy) = s.center();
                let rad = (s.rotation as f64).to_radians();
                let hx = 0.5 * (rad.cos().abs() * s.size_x + rad.sin().abs() * s.size_y);
                let hy = 0.5 * (rad.sin().abs() * s.size_x + rad.cos().abs() * s.size_y);
                let hits_face = cx + hx > fbox[0] as f64
                    && cx - hx < fbox[2] as f64
                    && cy + hy > fbox[1] as f64
                    && cy - hy < fbox[3] as f64;
                assert!(
                    !hits_face,
                    "layer {idx} SHAPE_RECT overlaps face_box {:?}: center=({cx},{cy}), size=({},{})",
                    fbox, s.size_x, s.size_y
                );
            }
        }

        // 2. P1 验证：Master 下白发浅桃肌有独立 FaceBase，且 Skin/FaceBase 上禁止 18 烟灰 (364342) / 5 灰绿 (364329) 混色
        let opts_m = SolveOptions {
            preset: QualityPreset::Master,
            template_kind: TemplateKind::Transparent,
            cpu_only: true,
            max_layers: 130,
            sdf_rounds_override: Some(1),
            ..Default::default()
        };
        let proj_m = engine.generate_blueprint(&draft, &opts_m, |_| {}).unwrap();
        assert!(
            proj_m.layer_meta.iter().any(|m| {
                m.group == SemanticGroup::FaceBase || m.color_slot == ColorSlot::Skin
            }),
            "white-hair peach-skin character should emit independent FaceBase/Skin layer"
        );
        for (i, (st, meta)) in proj_m.stickers.iter().zip(&proj_m.layer_meta).enumerate() {
            if meta.role == "tone_stack"
                && (matches!(meta.group, SemanticGroup::FaceBase | SemanticGroup::FaceShadow)
                    || matches!(meta.color_slot, ColorSlot::Skin | ColorSlot::SkinShadow))
            {
                assert!(
                    st.paster_id != 364342 && st.paster_id != 364329,
                    "layer {i} ({}) must NOT use 18 烟灰 (364342) or 5 灰绿 (364329) on skin/face",
                    meta.name
                );
            }
        }
    }
}

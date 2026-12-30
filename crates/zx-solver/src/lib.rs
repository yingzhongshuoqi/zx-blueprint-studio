//! 《诛仙绘境》矢量几何分解、共享罩色层、跨显卡 `wgpu` LIVE-SDF 联合精修与主求解引擎。

pub mod glaze;
pub mod pipeline;
pub mod vector_decomp;
pub mod wgpu_sdf;

pub use glaze::{insert_shared_canonical_glazes, insert_shared_skin_glaze};
pub use pipeline::{ArtisanEngine, QualityPreset, SolveOptions, SolveProgress};
pub use vector_decomp::{decompose_cel_draft, douglas_peucker, euclidean_distance_transform_sq, moore_boundary_trace};
pub use wgpu_sdf::{enumerate_gpu_devices, GpuCandidate, GpuDeviceInfo, SdfAccelerator};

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
        let doc = BlueprintDoc::from_stickers(proj.stickers.clone());
        verify_v1(&doc, true).unwrap();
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
}

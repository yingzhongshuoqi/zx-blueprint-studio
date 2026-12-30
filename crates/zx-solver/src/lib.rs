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
}

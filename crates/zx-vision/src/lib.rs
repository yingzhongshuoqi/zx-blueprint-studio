//! 《诛仙绘境》视觉解析、智能抠图、画师赛璐璐色稿编译与语义 Z 轴分层引擎。

pub mod cel_compiler;
pub mod depth_planner;
pub mod face_artisan;
pub mod matting;

pub use cel_compiler::{
    compile_cel_draft, compile_cel_draft_with_unify, CelDraft, CelRegion, ColorRecipe,
    ColorSlotSummary, DraftOptions, LineartStyle, SolverMode,
};
pub use depth_planner::{
    detect_face_features, detect_face_features_pure_rust, plan_depth_order, DepthPlan, FaceFeatures,
    LayerPlan, TriMask,
};
pub use face_artisan::{
    build_face_guidance, detect_multiscale_face_parts_rust, generate_face_vectors, ArtisanSticker,
    FaceVectorBundle, FeatureRoi, RustFaceParts, SymmetryPairHint,
};
pub use matting::{extract_foreground_and_compose, BgMode, ComposeConfig, LayoutMode, MattingResult};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn test_pure_rust_matting_and_enclosed_cavity() {
        // 构造纯白底 + 蓝色空心环（中间含纯白封闭空腔）+ 顶部白色头发高光
        let mut img = RgbaImage::from_pixel(320, 240, Rgba([255, 255, 255, 255]));
        for y in 40..200 {
            for x in 60..260 {
                let dx = x as f32 - 160.0;
                let dy = y as f32 - 120.0;
                let r = dx.hypot(dy);
                if (42.0..=78.0).contains(&r) {
                    img.put_pixel(x, y, Rgba([30, 75, 145, 255]));
                }
            }
        }
        let res = extract_foreground_and_compose(&img, &ComposeConfig::default(), None);
        assert_eq!(res.canvas_rgba.dimensions(), (1280, 960));
        assert_eq!(res.fg_mask.len(), 1280 * 960);
        // 画布四个角落必为透明背景
        assert_eq!(res.fg_mask[0], 0);
        assert_eq!(res.fg_mask[1279], 0);
        // 环中心（封闭纯白空腔）应被自动镂空！
        let cx = (res.fg_bbox[0] + res.fg_bbox[2]) / 2;
        let cy = (res.fg_bbox[1] + res.fg_bbox[3]) / 2;
        assert_eq!(res.fg_mask[(cy * 1280 + cx) as usize], 0, "enclosed pure white cavity should be hollowed");
    }

    #[test]
    fn test_cel_compiler_and_depth_planner() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        // 画一个带深色轮廓与粉肌脸部的简约角色色块
        for y in 30..270 {
            for x in 80..320 {
                img.put_pixel(x, y, Rgba([24, 72, 120, 255]));
            }
        }
        for y in 60..170 {
            for x in 140..260 {
                img.put_pixel(x, y, Rgba([242, 224, 218, 255]));
            }
        }
        for y in 95..118 {
            for x in 165..190 {
                img.put_pixel(x, y, Rgba([28, 82, 168, 255]));
            }
            for x in 210..235 {
                img.put_pixel(x, y, Rgba([28, 82, 168, 255]));
            }
        }

        let draft = compile_cel_draft(&img, &DraftOptions::default());
        assert!(!draft.regions.is_empty());
        assert!(!draft.recipes.is_empty());
        let plan = plan_depth_order(&draft);
        assert_eq!(plan.ordered.len(), draft.regions.len());
        assert!(plan.ordered.iter().all(|lp| lp.z_tier <= 4));
    }

    #[test]
    fn test_solid_default_and_controllable_skin_glaze() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        for y in 40..260 {
            for x in 100..300 {
                img.put_pixel(x, y, Rgba([24, 72, 120, 255]));
            }
        }
        for y in 80..180 {
            for x in 150..250 {
                img.put_pixel(x, y, Rgba([248, 224, 214, 255]));
            }
        }
        for y in 110..130 {
            for x in 168..188 {
                img.put_pixel(x, y, Rgba([25, 35, 65, 255]));
            }
            for x in 212..232 {
                img.put_pixel(x, y, Rgba([25, 35, 65, 255]));
            }
        }

        let default_opts = DraftOptions::default();
        assert_eq!(default_opts.skin_pink_alpha, 0);
        let solid_draft = compile_cel_draft(&img, &default_opts);
        assert_eq!(solid_draft.skin_glaze_alpha, 0);
        assert!(
            solid_draft.recipes.iter().all(|r| r.glaze_idx.is_none() && r.glaze_alpha == 100),
            "default mode must emit 100% pure solid recipes"
        );

        let mut glaze_opts = DraftOptions::default();
        glaze_opts.skin_pink_alpha = 24;
        let glaze_draft = compile_cel_draft(&img, &glaze_opts);
        assert_eq!(glaze_draft.skin_glaze_alpha, 24);
        assert!(
            glaze_draft.recipes.iter().any(|r| r.is_shared_skin_glaze && r.glaze_alpha == 24),
            "explicit skin_pink_alpha > 0 must keep controllable skin glaze branch"
        );
    }

    #[test]
    fn test_angularity_origami_vs_circle() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([240, 244, 248, 255]));
        // 左侧：锐利折纸三角形（红）
        for y in 50..230 {
            let t = (y - 50) as f32 / 180.0;
            let half_w = (t * 75.0) as i32;
            for x in (110 - half_w)..=(110 + half_w) {
                img.put_pixel(x as u32, y as u32, Rgba([225, 72, 68, 255]));
            }
        }
        // 右侧：光滑正圆（蓝）
        for y in 50..230 {
            for x in 220..380 {
                let dx = x as f32 - 300.0;
                let dy = y as f32 - 140.0;
                if dx * dx + dy * dy <= 70.0 * 70.0 {
                    img.put_pixel(x as u32, y as u32, Rgba([25, 75, 130, 255]));
                }
            }
        }
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        let draft = compile_cel_draft(&img, &opts);
        let tri_reg = draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && !r.is_bg_band && r.avg_rgb[0] > 180 && r.avg_rgb[2] < 120)
            .max_by_key(|r| r.area)
            .expect("origami triangle region");
        let circle_reg = draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && !r.is_bg_band && r.avg_rgb[2] > 90 && r.avg_rgb[0] < 80)
            .max_by_key(|r| r.area)
            .expect("circle region");
        assert!(
            tri_reg.angularity >= 0.55,
            "origami triangle should have high angularity, got {}",
            tri_reg.angularity
        );
        assert!(
            circle_reg.angularity < 0.45,
            "smooth circle should have low angularity, got {}",
            circle_reg.angularity
        );
        assert!(tri_reg.angularity > circle_reg.angularity + 0.25);
    }

    #[test]
    fn test_light_skin_white_hair_anti_collapse() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([30, 40, 70, 255]));
        // 顶部大片亮白头发
        for y in 20..125 {
            for x in 100..300 {
                img.put_pixel(x, y, Rgba([244, 248, 250, 255]));
            }
        }
        // 中部紧邻白发的极浅肤色脸部（无粗黑线隔开，仅靠极浅肤暖色与白发相邻）
        for y in 125..245 {
            for x in 135..265 {
                img.put_pixel(x, y, Rgba([246, 238, 230, 255]));
            }
        }
        // 脸部左右两侧冷白垂发
        for y in 125..250 {
            for x in 100..135 {
                img.put_pixel(x, y, Rgba([244, 248, 250, 255]));
            }
            for x in 265..300 {
                img.put_pixel(x, y, Rgba([244, 248, 250, 255]));
            }
        }
        // 双眼锚点以确保检测到人脸
        for y in 155..175 {
            for x in 158..180 {
                img.put_pixel(x, y, Rgba([35, 50, 95, 255]));
            }
            for x in 220..242 {
                img.put_pixel(x, y, Rgba([35, 50, 95, 255]));
            }
        }

        let draft = compile_cel_draft(&img, &DraftOptions::default());
        assert!(draft.face.is_some(), "face should be detected");
        let skin_regions: Vec<_> = draft
            .regions
            .iter()
            .filter(|r| matches!(r.slot, zx_core::palette::ColorSlot::Skin | zx_core::palette::ColorSlot::SkinShadow))
            .collect();
        let hair_regions: Vec<_> = draft
            .regions
            .iter()
            .filter(|r| r.slot == zx_core::palette::ColorSlot::HairBase)
            .collect();
        assert!(!skin_regions.is_empty(), "skin region must exist");
        assert!(!hair_regions.is_empty(), "white hair region must exist");
        // 绝对禁止将 Skin/SkinShadow 与 HairBase 合并进同一 CelRegion ID 或同一 recipe_idx
        for sr in &skin_regions {
            for hr in &hair_regions {
                assert_ne!(sr.id, hr.id);
                assert_ne!(sr.recipe_idx, hr.recipe_idx);
            }
        }
    }

    #[test]
    fn test_fine_line_preserved_without_5x5_erosion() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        // 主体白色色块 + 内部 2px 极细深蓝发丝分割线（过去 5×5 众数极易抹掉未进 lineart_mask 的细结构）
        for y in 40..260 {
            for x in 80..320 {
                img.put_pixel(x, y, Rgba([242, 246, 250, 255]));
            }
        }
        // 外框暗线保证白块稳健留存
        for y in 40..260 {
            for dx in 0..3 {
                img.put_pixel(80 + dx, y, Rgba([24, 52, 96, 255]));
                img.put_pixel(317 + dx, y, Rgba([24, 52, 96, 255]));
            }
        }
        for x in 80..320 {
            for dy in 0..3 {
                img.put_pixel(x, 40 + dy, Rgba([24, 52, 96, 255]));
                img.put_pixel(x, 257 + dy, Rgba([24, 52, 96, 255]));
            }
        }
        // 中央绘制 2px 宽细线
        for y in 75..220 {
            img.put_pixel(199, y, Rgba([26, 62, 118, 255]));
            img.put_pixel(200, y, Rgba([26, 62, 118, 255]));
        }

        let mut opts = DraftOptions::default();
        opts.solver_mode = SolverMode::SmoothVector;
        let draft = compile_cel_draft(&img, &opts);
        let fine_line_px = draft
            .regions
            .iter()
            .filter(|r| r.is_lineart || r.avg_rgb[0] < 80)
            .map(|r| r.area)
            .sum::<usize>();
        assert!(fine_line_px > 400, "fine lineart must remain preserved under SmoothVector");
        // 检查画布中央区域确有 lineart_mask 激活
        let center_la = (180..780)
            .filter(|&y| (450..650).any(|x| draft.lineart_mask[y * 1280 + x] >= 110))
            .count();
        assert!(center_la >= 120, "vertical 2px divider line must survive in lineart_mask");
    }

    #[test]
    fn test_face_guidance_and_asymmetry_exemption() {
        // 1. 构造对称正脸：确认旧刚性图章返回空 Vec，且对称置信度 >= 0.65
        let mut sym_img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        for y in 30..270 {
            for x in 80..320 {
                sym_img.put_pixel(x, y, Rgba([24, 72, 120, 255]));
            }
        }
        for y in 60..210 {
            for x in 130..270 {
                sym_img.put_pixel(x, y, Rgba([248, 224, 212, 255]));
            }
        }
        for y in 105..132 {
            for x in 155..182 {
                sym_img.put_pixel(x, y, Rgba([25, 35, 68, 255]));
            }
            for x in 218..245 {
                sym_img.put_pixel(x, y, Rgba([25, 35, 68, 255]));
            }
        }
        let sym_draft = compile_cel_draft(&sym_img, &DraftOptions::default());
        let sym_guide = build_face_guidance(&sym_draft);
        assert!(sym_guide.under_glaze.is_empty());
        assert!(sym_guide.eyes_and_brows.is_empty());
        assert!(sym_guide.brows_over_hair.is_empty());
        assert!(generate_face_vectors(&sym_draft).eyes_and_brows.is_empty());
        assert!(!sym_guide.feature_rois.is_empty());
        for roi in &sym_guide.feature_rois {
            assert!((4.0..=110.0).contains(&roi.weight_mul));
            assert!(roi.min_prim_px >= 10.0);
        }
        if let Some(hint) = sym_guide.symmetry_hints.first() {
            assert!(
                hint.confidence >= 0.65,
                "symmetric face should have confidence >= 0.65, got {}",
                hint.confidence
            );
        }

        // 2. 构造单眼眨眼/强斜刘海遮挡的非对称人脸：必须自动豁免 (confidence < 0.65)
        let mut asym_draft = sym_draft.clone();
        if let Some(face) = asym_draft.face.as_mut() {
            // 模拟右眼缺失（仅检出左眼）
            face.right_eye = None;
        }
        let asym_guide = build_face_guidance(&asym_draft);
        assert!(
            asym_guide.symmetry_hints.iter().all(|h| h.confidence < 0.65),
            "single-eye face must be exempted from symmetry constraint"
        );

        // 模拟眨眼大小眼差异（右眼面积显著小于左眼）
        let mut wink_img = sym_img.clone();
        for y in 105..132 {
            for x in 218..245 {
                // 抹去右眼大部分黑瞳，只留一条 2px 闭眼细线
                if y != 120 {
                    wink_img.put_pixel(x, y, Rgba([248, 224, 212, 255]));
                }
            }
        }
        // 在左侧加上斜刘海遮挡
        for y in 60..145 {
            for x in 130..195 {
                wink_img.put_pixel(x, y, Rgba([20, 68, 120, 255]));
            }
        }
        let wink_draft = compile_cel_draft(&wink_img, &DraftOptions::default());
        let wink_guide = build_face_guidance(&wink_draft);
        assert!(
            wink_guide.symmetry_hints.iter().all(|h| h.confidence < 0.65),
            "asymmetric wink/bangs face must have confidence < 0.65"
        );
    }

    #[test]
    fn test_keep_mode_multilayer_bg_and_z_tiers() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([245, 220, 170, 255]));
        // 3 条彩虹横条背景带
        for y in 0..100 {
            for x in 0..400 {
                img.put_pixel(x, y, Rgba([100, 190, 185, 255]));
            }
        }
        for y in 100..200 {
            for x in 0..400 {
                img.put_pixel(x, y, Rgba([242, 180, 176, 255]));
            }
        }
        // 中央主体
        for y in 80..240 {
            for x in 130..270 {
                img.put_pixel(x, y, Rgba([28, 72, 120, 255]));
            }
        }
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        let draft = compile_cel_draft(&img, &opts);
        let bg_band_cnt = draft.regions.iter().filter(|r| r.is_bg_band).count();
        assert!(bg_band_cnt >= 2, "Keep mode should identify multi-layer background bands, got {}", bg_band_cnt);
        let plan = plan_depth_order(&draft);
        assert!(plan.ordered.iter().all(|lp| lp.z_tier <= 4));
        for lp in &plan.ordered {
            if draft.regions[lp.region_id].is_bg_band {
                assert_eq!(lp.z_tier, 0, "bg band must map to z_tier = 0");
            }
        }
    }

    #[test]
    fn test_white_bg_origami_and_ornament_matting() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        // 中央无黑框折纸白色切面 + 冷灰阴影切面
        for y in 60..240 {
            for x in 140..260 {
                if x < 200 {
                    img.put_pixel(x, y, Rgba([249, 251, 254, 255]));
                } else {
                    img.put_pixel(x, y, Rgba([220, 228, 240, 255]));
                }
            }
        }
        // 右上角外围独立高对比粉白爱心小装饰
        for y in 30..65 {
            for x in 320..355 {
                let dx = x as f32 - 337.0;
                let dy = y as f32 - 47.0;
                let r = dx.hypot(dy);
                if (10.0..=15.0).contains(&r) {
                    img.put_pixel(x, y, Rgba([239, 140, 150, 255]));
                } else if r < 10.0 {
                    img.put_pixel(x, y, Rgba([254, 246, 248, 255]));
                }
            }
        }

        let res = extract_foreground_and_compose(&img, &ComposeConfig::default(), None);
        let fg_count = res.fg_mask.iter().filter(|&&v| v > 128).count();
        assert!(fg_count > 10_000, "white origami & ornament foreground should be preserved");
        // 检查右上区域独立高对比粉白装饰确实被保留在 fg_mask 中
        let ornament_hits = (0..320)
            .flat_map(|y| (920..1200).map(move |x| (x, y)))
            .filter(|&(x, y)| res.fg_mask[y * 1280 + x] > 128)
            .count();
        assert!(ornament_hits > 100, "external high-contrast ornament should be preserved");
    }

    #[test]
    fn test_warm_pink_blush_exempt_from_lineart_and_edge_defringe() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        // 深藏蓝头发外框
        for y in 30..270 {
            for x in 80..320 {
                img.put_pixel(x, y, Rgba([20, 74, 116, 255]));
            }
        }
        // 暖奶油色脸庞
        for y in 65..220 {
            for x in 130..270 {
                img.put_pixel(x, y, Rgba([248, 228, 200, 255]));
            }
        }
        // 在脸颊与深蓝外框之间故意放置 1px 抗锯齿灰绿过渡带（应被 Edge De-fringing 消除）
        for y in 65..220 {
            img.put_pixel(129, y, Rgba([164, 202, 182, 255]));
            img.put_pixel(270, y, Rgba([164, 202, 182, 255]));
        }
        // 双眼
        for y in 105..130 {
            for x in 155..180 {
                img.put_pixel(x, y, Rgba([20, 40, 80, 255]));
            }
            for x in 220..245 {
                img.put_pixel(x, y, Rgba([20, 40, 80, 255]));
            }
        }
        // 脸颊两道细斜粉腮红 //（高暖红彩度，绝对不可被黑帽误判为深蓝线稿！）
        for t in 0..18 {
            for dx in 0..3 {
                img.put_pixel(152 + t / 2 + dx, 152 + t, Rgba([239, 175, 173, 255]));
                img.put_pixel(234 + t / 2 + dx, 152 + t, Rgba([239, 175, 173, 255]));
            }
        }

        let draft = compile_cel_draft(&img, &DraftOptions::default());
        // 检查腮红区域在 draft 中未落入线稿，而是保留为暖樱粉/肤影
        let pink_regions: usize = draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && r.avg_rgb[0] >= 220 && r.avg_rgb[0] as i32 - r.avg_rgb[1] as i32 >= 20)
            .map(|r| r.area)
            .sum();
        assert!(pink_regions >= 150, "pink blush strokes must remain pink, not navy lineart");

        // 检查 1px 抗锯齿灰绿脏边已被投影消除
        let false_sage_px: usize = draft
            .regions
            .iter()
            .filter(|r| draft.recipes[r.recipe_idx].base_idx == 5 && r.area < 400)
            .map(|r| r.area)
            .sum();
        assert_eq!(false_sage_px, 0, "1px anti-aliased sage fringe should be de-fringed");
    }

    #[test]
    fn test_pure_white_enclosed_cavity_with_dark_and_pastel_wall() {
        let mut img = RgbaImage::from_pixel(320, 240, Rgba([255, 255, 255, 255]));
        // 构造主体：左侧深藏蓝外套+手套 + 右侧浅冰蓝头发阴影共同围出一个纯白封闭背景空腔
        for y in 40..200 {
            for x in 80..240 {
                let in_hole = (135..=175).contains(&x) && (90..=150).contains(&y);
                if in_hole {
                    img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                } else if x < 175 {
                    img.put_pixel(x, y, Rgba([20, 62, 112, 255])); // 深色前景墙 (>= 45% 围墙)
                } else {
                    img.put_pixel(x, y, Rgba([212, 224, 242, 255])); // 浅冰蓝阴影墙
                }
            }
        }
        let res = extract_foreground_and_compose(&img, &ComposeConfig::default(), None);
        let cx = (res.fg_bbox[0] + res.fg_bbox[2]) / 2;
        let cy = (res.fg_bbox[1] + res.fg_bbox[3]) / 2;
        // 查找画布中空腔中心（原图 x=155/320, y=120/240 在左移居中后的位置附近）是否被正确镂空
        let hole_bg_px = (res.fg_bbox[1]..res.fg_bbox[3])
            .flat_map(|y| (res.fg_bbox[0]..res.fg_bbox[2]).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let p = res.canvas_rgba.get_pixel(x, y).0;
                res.fg_mask[(y * 1280 + x) as usize] == 0 && p[0] >= 245 && p[1] >= 245 && p[2] >= 245
            })
            .count();
        let _ = (cx, cy);
        assert!(hole_bg_px > 2_000, "pure white enclosed cavity surrounded by >=45% dark wall + pastel shading must be hollowed, got {}", hole_bg_px);
    }

    #[test]
    fn test_fair_skin_no_lemon_yellow_and_r3_palette_mapping() {
        // 1. 白皙肤色保留 17 象牙白（绝不强推成 12 米黄柠檬黄），且交界有 1.5..2px 分割线
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 255]));
        for y in 20..120 {
            for x in 100..300 {
                img.put_pixel(x, y, Rgba([244, 248, 252, 255]));
            }
        }
        for y in 120..240 {
            for x in 135..265 {
                img.put_pixel(x, y, Rgba([252, 238, 232, 255])); // 白皙暖肤 (lum=242, r-b=20)
            }
        }
        for y in 150..170 {
            for x in 160..180 {
                img.put_pixel(x, y, Rgba([25, 35, 70, 255]));
            }
            for x in 220..240 {
                img.put_pixel(x, y, Rgba([25, 35, 70, 255]));
            }
        }
        // 细浅暖棕微笑唇弧
        for x in 188..212 {
            img.put_pixel(x, 206, Rgba([160, 125, 115, 255]));
        }
        let draft = compile_cel_draft(&img, &DraftOptions::default());
        let skin_reg = draft
            .regions
            .iter()
            .filter(|r| r.slot == zx_core::palette::ColorSlot::Skin)
            .max_by_key(|r| r.area)
            .expect("skin region");
        assert_eq!(
            draft.recipes[skin_reg.recipe_idx].base_idx, 17,
            "fair anime skin must stay ivory white (17), not lemon yellow (12)"
        );
        // 微笑唇弧应在 lineart_mask 或线稿区域中留存
        let mouth_line_hits = draft
            .regions
            .iter()
            .filter(|r| r.is_lineart && r.bbox[1] > 400 && r.bbox[3] < 850)
            .map(|r| r.area)
            .sum::<usize>();
        assert!(mouth_line_hits >= 15, "thin smile line should survive in draft");

        // 2. 浅天蓝背景 (21ad9f66) + 银灰金属盆 (whale) + 紫色能量弧 (gojo) 色板映射检验
        let mut p_img = RgbaImage::from_pixel(400, 300, Rgba([207, 230, 247, 255])); // 浅天蓝底
        for y in 40..180 {
            for x in 60..190 {
                p_img.put_pixel(x, y, Rgba([163, 182, 196, 255])); // 银灰冷金属
            }
        }
        for y in 60..220 {
            for x in 230..340 {
                p_img.put_pixel(x, y, Rgba([126, 75, 127, 255])); // 紫色能量弧
            }
        }
        let mut k_opts = DraftOptions::default();
        k_opts.compose.bg_mode = BgMode::Keep;
        k_opts.compose.layout = LayoutMode::Fit;
        let p_draft = compile_cel_draft(&p_img, &k_opts);
        let bg_reg = p_draft
            .regions
            .iter()
            .filter(|r| r.is_bg_band)
            .max_by_key(|r| r.area)
            .expect("sky bg");
        assert_eq!(
            p_draft.recipes[bg_reg.recipe_idx].base_idx, 17,
            "pastel light sky-blue bg should map to 17 (象牙白), not neon cyan 10"
        );
        // 紫色块应映射为 1 玫红，冷灰金属应映射为 5 灰绿或 18 烟灰，禁止映射成 10 碧青
        assert!(
            p_draft.recipes.iter().any(|r| r.base_idx == 1),
            "purple cluster should map to magenta (1)"
        );
        assert!(
            !p_draft.recipes.iter().any(|r| r.base_idx == 10),
            "silver-gray metal and sky-blue should not map to vivid cyan (10)"
        );
    }

    #[test]
    fn test_r3_curved_arc_angularity_peach_skin_ice_blue_and_watermark() {
        // 1. 弯曲月牙能量弧：angularity < 0.35 且 Keep 模式下内部细弯弧标记为 is_bg_band = true
        let mut arc_img = RgbaImage::from_pixel(400, 300, Rgba([26, 32, 30, 255]));
        for y in 40..250 {
            for x in 60..240 {
                let dx1 = x as f32 - 175.0;
                let dy1 = y as f32 - 145.0;
                let r1 = dx1.hypot(dy1);
                let dx2 = x as f32 - 183.0;
                let dy2 = y as f32 - 145.0;
                let r2 = dx2.hypot(dy2);
                if r1 <= 92.0 && r2 >= 88.0 && x < 175 {
                    arc_img.put_pixel(x, y, Rgba([160, 75, 165, 255]));
                }
            }
        }
        // 中部飘浮水平灰白水印条（y ≈ 60%）
        for gi in 0..4u32 {
            let x0 = 50 + gi * 18;
            for y in 180..192 {
                for x in x0..(x0 + 10) {
                    if (x + y) % 2 == 0 || y == 180 || x == x0 {
                        arc_img.put_pixel(x, y, Rgba([210, 212, 215, 255]));
                    }
                }
            }
        }
        let mut k_opts = DraftOptions::default();
        k_opts.compose.bg_mode = BgMode::Keep;
        k_opts.compose.layout = LayoutMode::Fit;
        let arc_draft = compile_cel_draft(&arc_img, &k_opts);
        let purple_arc = arc_draft
            .regions
            .iter()
            .filter(|r| arc_draft.recipes[r.recipe_idx].base_idx == 1)
            .max_by_key(|r| r.area)
            .expect("curved purple arc region");
        assert!(
            purple_arc.angularity < 0.35,
            "curved crescent arc must have angularity < 0.35, got {:.3}",
            purple_arc.angularity
        );
        assert!(
            purple_arc.is_bg_band,
            "interior thin curved arc in Keep mode should be marked is_bg_band"
        );
        let extra_gray_wm = arc_draft
            .regions
            .iter()
            .filter(|r| !r.is_bg_band && r.area < 550 && arc_draft.recipes[r.recipe_idx].base_idx == 18)
            .count();
        assert_eq!(
            extra_gray_wm, 0,
            "mid-canvas horizontal watermark glyphs should be absorbed"
        );

        // 2. 21ad9f66 浅桃白肌 [251, 233, 220] 保留 17 象牙白，4cb56b46 冰蓝发影 [181, 208, 240] 禁映 5 灰绿并精确映射为 10 碧青
        let mut peach_img = RgbaImage::from_pixel(400, 400, Rgba([202, 229, 246, 255]));
        // 头发白底 + 冰蓝发影 + 藏蓝衣领 + 碧青瞳孔
        for y in 40..360 {
            for x in 90..310 {
                peach_img.put_pixel(x, y, Rgba([244, 247, 252, 255]));
            }
        }
        for y in 60..240 {
            for x in 95..140 {
                peach_img.put_pixel(x, y, Rgba([181, 208, 240, 255]));
            }
        }
        for y in 260..360 {
            for x in 100..300 {
                peach_img.put_pixel(x, y, Rgba([28, 65, 110, 255]));
            }
        }
        // 浅桃白皙脸庞 [251, 233, 220] + 双眼（触发人脸锚点）
        for y in 120..250 {
            for x in 145..255 {
                peach_img.put_pixel(x, y, Rgba([251, 233, 220, 255]));
            }
        }
        for y in 158..184 {
            for x in 162..182 {
                peach_img.put_pixel(x, y, Rgba([85, 192, 212, 255]));
            }
            for x in 218..238 {
                peach_img.put_pixel(x, y, Rgba([85, 192, 212, 255]));
            }
        }
        let peach_draft = compile_cel_draft(&peach_img, &k_opts);
        let peach_skin = peach_draft
            .regions
            .iter()
            .filter(|r| r.slot == zx_core::palette::ColorSlot::Skin)
            .max_by_key(|r| r.area)
            .expect("peach skin region");
        assert_eq!(
            peach_draft.recipes[peach_skin.recipe_idx].base_idx, 17,
            "pale peach [251, 233, 220] skin must stay ivory white (17), not lemon yellow (12)"
        );
        assert!(
            !peach_draft.recipes.iter().any(|r| r.base_idx == 5),
            "ice-blue hair shadow [181, 208, 240] must NOT map to 5 (灰绿)"
        );
        let ice_shadow_reg = peach_draft
            .regions
            .iter()
            .filter(|r| {
                !r.is_lineart
                    && !r.is_bg_band
                    && r.bbox[0] < 480
                    && r.bbox[1] < 800
                    && peach_draft.recipes[r.recipe_idx].base_idx == 10
            })
            .max_by_key(|r| r.area)
            .expect("ice-blue hair shadow region [181, 208, 240] must map directly to 10 (碧青)");
        assert_eq!(
            peach_draft.recipes[ice_shadow_reg.recipe_idx].base_idx, 10,
            "ice-blue hair shadow [181, 208, 240] itself must have base_idx == 10 (碧青)"
        );

        // 3. Keep 模式左侧拼接灰竖条清理
        let mut pillar_img = RgbaImage::from_pixel(400, 300, Rgba([24, 34, 48, 255]));
        for y in 0..300 {
            for x in 0..10 {
                pillar_img.put_pixel(x, y, Rgba([130, 134, 138, 255]));
            }
        }
        for y in 60..240 {
            for x in 120..280 {
                pillar_img.put_pixel(x, y, Rgba([240, 244, 248, 255]));
            }
        }
        let mat = extract_foreground_and_compose(&pillar_img, &k_opts.compose, None);
        let left_edge_px = mat.canvas_rgba.get_pixel(2, 150);
        assert!(
            left_edge_px[0] < 70 && left_edge_px[2] < 90,
            "left gray splicing pillar should be replaced by dark interior bg, got {:?}",
            left_edge_px
        );
    }

    #[test]
    fn test_edge_unmixing_and_is_boundary_region() {
        // 构造深藏蓝 [20, 74, 116] 与 象牙白 [238, 247, 242] 交界处 2px 线性抗锯齿过渡带
        // 线性中点 [129, 160, 179] 在未解混前极易落入烟灰/灰绿；Edge Unmixing 应将其直接吸附至端点
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([238, 247, 242, 255]));
        for y in 40..260 {
            for x in 60..200 {
                img.put_pixel(x, y, Rgba([20, 74, 116, 255]));
            }
            for x in 200..202 {
                img.put_pixel(x, y, Rgba([129, 160, 179, 255]));
            }
        }
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        let draft = compile_cel_draft(&img, &opts);

        let false_fringe_px: usize = draft
            .regions
            .iter()
            .filter(|r| {
                let b = draft.recipes[r.recipe_idx].base_idx;
                (b == 5 || b == 18) && r.area < 2_000
            })
            .map(|r| r.area)
            .sum();
        assert_eq!(false_fringe_px, 0, "2px linear blend band should be unmixed to endpoints");
        assert!(!draft.is_boundary_region(usize::MAX));
    }

    #[test]
    fn test_white_hair_never_misclassified_as_frame() {
        // 1. 透明底大白发包裹面部（厚度 > 26px，Slot 为 HairBase）：严禁判为 SemanticGroup::Frame
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([255, 255, 255, 0]));
        // 倒 U 型白发包裹面部
        for y in 20..220 {
            for x in 80..320 {
                img.put_pixel(x, y, Rgba([244, 248, 252, 255]));
            }
        }
        // 中部肤色脸庞
        for y in 70..190 {
            for x in 140..260 {
                img.put_pixel(x, y, Rgba([246, 232, 220, 255]));
            }
        }
        // 双眼
        for y in 110..130 {
            for x in 160..180 {
                img.put_pixel(x, y, Rgba([25, 35, 70, 255]));
            }
            for x in 220..240 {
                img.put_pixel(x, y, Rgba([25, 35, 70, 255]));
            }
        }
        // 深色下衣躯干（不被白发完全包围全部主躯干）
        for y in 190..285 {
            for x in 110..290 {
                img.put_pixel(x, y, Rgba([28, 65, 110, 255]));
            }
        }
        let draft = compile_cel_draft(&img, &DraftOptions::default());
        let plan = plan_depth_order(&draft);
        assert!(
            plan.ordered
                .iter()
                .all(|lp| lp.group != zx_core::palette::SemanticGroup::Frame),
            "white hair enclosing face must NEVER be misclassified as SemanticGroup::Frame"
        );
    }

    #[test]
    fn test_origami_angularity_not_suppressed_by_bow_curve() {
        // 1. 折纸直线五边形：长直边占比 >= 0.50，不应被 bow_curve_frac 误压低 angularity
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([240, 244, 248, 255]));
        for y in 75..195 {
            let t = (y - 75) as f32 / 120.0;
            let x_left = if y < 135 {
                125 - ((y - 75) as f32 * 0.45) as i32
            } else {
                98 + ((y - 135) as f32 * 0.5) as i32
            };
            let x_right = 215 + (t * 25.0) as i32;
            for x in x_left..=x_right {
                img.put_pixel(x as u32, y as u32, Rgba([225, 72, 68, 255]));
            }
        }
        // 2. 眼罩深灰褶皱 (L* ∈ [22, 65], C* < 10) 与 炭黑底色共存，应保留 18 烟灰而不并入 19 炭黑
        for y in 40..240 {
            for x in 280..370 {
                let c = if (90..150).contains(&y) && (300..350).contains(&x) {
                    Rgba([88, 92, 94, 255]) // L* ≈ 39, C* < 3
                } else {
                    Rgba([28, 34, 32, 255]) // 炭黑
                };
                img.put_pixel(x, y, c);
            }
        }
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        let draft = compile_cel_draft(&img, &opts);
        let origami_reg = draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && !r.is_bg_band && r.avg_rgb[0] > 180 && r.avg_rgb[2] < 120)
            .max_by_key(|r| r.area)
            .expect("origami polygon");
        assert!(
            origami_reg.angularity >= 0.50,
            "straight-edged origami polygon should preserve angularity >= 0.50, got {}",
            origami_reg.angularity
        );
        assert!(
            draft.recipes.iter().any(|r| r.base_idx == 18),
            "dark gray eye-mask fold (L* in [22,65], C*<10) must preserve 18 (烟灰) cluster"
        );
    }

    #[test]
    fn test_whale_left_gray_splicing_bar_cleanup() {
        // Keep 模式左侧 24px 低方差均匀灰竖条（与邻近主背景色差 ~24 >= 18，自身 std <= 16）
        let mut img = RgbaImage::from_pixel(480, 360, Rgba([224, 232, 240, 255]));
        for y in 0..360 {
            for x in 0..24 {
                let v = if y % 2 == 0 { 198 } else { 202 };
                img.put_pixel(x, y, Rgba([v, v + 2, v + 4, 255]));
            }
        }
        for y in 80..280 {
            for x in 140..340 {
                img.put_pixel(x, y, Rgba([28, 65, 110, 255]));
            }
        }
        let mut cfg = ComposeConfig::default();
        cfg.bg_mode = BgMode::Keep;
        cfg.layout = LayoutMode::Fit;
        let mat = extract_foreground_and_compose(&img, &cfg, None);
        let px = mat.canvas_rgba.get_pixel(8, 180).0;
        assert!(
            px[0] >= 218 && px[2] >= 234,
            "24px left gray splicing bar (diff>=18, std<=16) should be cleaned to main bg, got {:?}",
            px
        );
    }

    #[test]
    fn test_gojo_dark_bg_top_white_spikes_no_barcode_artifact() {
        // 1. 深炭黑底顶部靠近 y=10..32 处有白发尖刺：绝不可将白发竖直外推成 y=0..60 条形码伪影
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([26, 30, 32, 255]));
        for y in 18..140 {
            let half = ((y - 18) / 3).max(2);
            for x in (140 - half)..=(140 + half) {
                img.put_pixel(x, y, Rgba([244, 247, 250, 255]));
            }
            for x in (250 - half)..=(250 + half) {
                img.put_pixel(x, y, Rgba([87, 195, 194, 255]));
            }
        }
        let mut cfg = ComposeConfig::default();
        cfg.bg_mode = BgMode::Keep;
        cfg.layout = LayoutMode::Fit;
        let mat = extract_foreground_and_compose(&img, &cfg, None);
        // 顶部 y=2..12 在 x=140 处应保持深炭黑背景，严禁出现白发外推竖条
        let top_px = mat.canvas_rgba.get_pixel(448, 8).0;
        assert!(
            top_px[0] < 60 && top_px[1] < 60 && top_px[2] < 60,
            "dark bg top edge above hair spikes must stay dark, got {:?}",
            top_px
        );
    }

    #[test]
    fn test_sky_blue_bg_stays_ivory_and_whale_basin_plus_blush_preserved() {
        // 2. 浅天蓝底 [201, 228, 247] (L*≈89.2) 即使邻接高亮白发 (L*≈98) 也应保留 17 象牙白，绝不变霓虹 10 碧青
        let mut sky_img = RgbaImage::from_pixel(400, 300, Rgba([201, 228, 247, 255]));
        for y in 60..240 {
            for x in 120..280 {
                sky_img.put_pixel(x, y, Rgba([250, 252, 255, 255]));
            }
        }
        let mut k_opts = DraftOptions::default();
        k_opts.compose.bg_mode = BgMode::Keep;
        k_opts.compose.layout = LayoutMode::Fit;
        let sky_draft = compile_cel_draft(&sky_img, &k_opts);
        let sky_bg = sky_draft
            .regions
            .iter()
            .filter(|r| r.is_bg_band)
            .max_by_key(|r| r.area)
            .expect("sky blue bg region");
        assert_eq!(
            sky_draft.recipes[sky_bg.recipe_idx].base_idx, 17,
            "pastel sky blue [201, 228, 247] (L*≈89.2) must stay 17 (象牙白), not neon cyan 10"
        );

        // 3. 纯无彩色中性灰背景 [186, 188, 190] (L*≈76, C*<4.5) 严禁映射为 5 灰绿（应归入 17/18）
        //    同时校验带微绿冷金属 [162, 182, 174] (C*>=4.5, a*<=-2.0) 允许映射 5 灰绿，且双颊 // 粉腮红不被抹除
        let mut whale_img = RgbaImage::from_pixel(400, 300, Rgba([240, 245, 250, 255]));
        // 纯无彩色中性灰渐变区（模拟 0ebf15fc 灰渐变背景）
        for y in 180..270 {
            for x in 80..320 {
                whale_img.put_pixel(x, y, Rgba([186, 188, 190, 255]));
            }
        }
        // 人物暖肤脸庞 + 双眼 + 双颊 2..3px // 粉色腮红
        for y in 50..180 {
            for x in 135..265 {
                whale_img.put_pixel(x, y, Rgba([248, 228, 212, 255]));
            }
        }
        for y in 90..112 {
            for x in 158..180 {
                whale_img.put_pixel(x, y, Rgba([24, 48, 92, 255]));
            }
            for x in 220..242 {
                whale_img.put_pixel(x, y, Rgba([24, 48, 92, 255]));
            }
        }
        for t in 0..20 {
            for dx in 0..3 {
                whale_img.put_pixel(152 + t / 2 + dx, 128 + t, Rgba([239, 175, 173, 255]));
                whale_img.put_pixel(232 + t / 2 + dx, 128 + t, Rgba([239, 175, 173, 255]));
            }
        }
        let whale_draft = compile_cel_draft(&whale_img, &k_opts);
        assert!(
            !whale_draft.recipes.iter().any(|r| r.base_idx == 5),
            "pure achromatic neutral gray [186, 188, 190] (L*≈76, C*<4.5) must NOT map to 5 (灰绿)"
        );
        let neutral_gray_reg = whale_draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && r.bbox[1] >= 540 && r.area >= 5_000)
            .max_by_key(|r| r.area)
            .expect("achromatic neutral gray region");
        let ng_base = whale_draft.recipes[neutral_gray_reg.recipe_idx].base_idx;
        assert!(
            matches!(ng_base, 17 | 18),
            "achromatic neutral gray [186, 188, 190] should map to 17 or 18, got {}",
            ng_base
        );
        let blush_area: usize = whale_draft
            .regions
            .iter()
            .filter(|r| !r.is_lineart && whale_draft.recipes[r.recipe_idx].base_idx == 0)
            .map(|r| r.area)
            .sum();
        assert!(
            blush_area >= 400,
            "cheek // pink blush strokes must be preserved without Edge Unmixing erasure, got {} px",
            blush_area
        );

        // 带微绿冷金属 [162, 182, 174] (C*>=4.5, a*<=-2.0) 允许映射 5 灰绿
        let mut metal_img = RgbaImage::from_pixel(400, 300, Rgba([240, 245, 250, 255]));
        for y in 80..220 {
            for x in 100..300 {
                metal_img.put_pixel(x, y, Rgba([162, 182, 174, 255]));
            }
        }
        let metal_draft = compile_cel_draft(&metal_img, &k_opts);
        assert!(
            metal_draft.recipes.iter().any(|r| r.base_idx == 5),
            "cool greenish metal gray [162, 182, 174] (C*>=4.5, a*<=-2.0) should allow 5 (灰绿)"
        );
    }

    #[test]
    fn test_split_horizontal_sky_rainbow_stripes_map_to_z_tier_zero() {
        // 4. 被中央角色劈成左右两段的水平天空/彩虹横条在 Keep 模式下必须全部归入 z_tier = 0
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([235, 180, 195, 255]));
        // 顶部左侧与右侧水平天空带（宽度各仅 35% < 45%）
        for y in 0..95 {
            for x in 0..400 {
                img.put_pixel(x, y, Rgba([130, 195, 225, 255]));
            }
        }
        // 中段彩虹横条
        for y in 95..185 {
            for x in 0..400 {
                img.put_pixel(x, y, Rgba([235, 170, 185, 255]));
            }
        }
        // 中央角色遮挡从顶到底劈开背景（头+躯干 x=140..260）
        for y in 0..300 {
            for x in 140..260 {
                img.put_pixel(x, y, Rgba([28, 65, 110, 255]));
            }
        }
        for y in 50..145 {
            for x in 160..240 {
                img.put_pixel(x, y, Rgba([248, 228, 212, 255]));
            }
        }
        for y in 80..102 {
            for x in 172..190 {
                img.put_pixel(x, y, Rgba([22, 34, 64, 255]));
            }
            for x in 210..228 {
                img.put_pixel(x, y, Rgba([22, 34, 64, 255]));
            }
        }
        let mut k_opts = DraftOptions::default();
        k_opts.compose.bg_mode = BgMode::Keep;
        k_opts.compose.layout = LayoutMode::Fit;
        let draft = compile_cel_draft(&img, &k_opts);
        let plan = plan_depth_order(&draft);
        let split_sky_non_z0: Vec<_> = plan
            .ordered
            .iter()
            .filter(|lp| {
                let reg = &draft.regions[lp.region_id];
                let bi = draft.recipes[reg.recipe_idx].base_idx;
                !reg.is_lineart && (bi == 10 || bi == 0) && reg.area >= 1_200 && lp.z_tier != 0
            })
            .collect();
        assert!(
            split_sky_non_z0.is_empty(),
            "split left/right horizontal sky/rainbow stripes must all map to z_tier = 0, found {:?}",
            split_sky_non_z0
        );
    }

    #[test]
    fn test_fair_peach_vs_wheat_skin_and_no_sage_face_contamination() {
        // 1. 浅桃白肌 [246, 224, 208]（lum=228.5 >= 222, warm_bias=38 > 34, green_bias=16 <= 18）
        //    + 暖奶油背景墙 [242, 232, 206] + 头发/衣领隔离框 + 灰绿噪点式面侧冷影 [176, 184, 178] + 白发冷阴影 [175, 198, 226]
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([242, 232, 206, 255]));
        // 顶部与两侧白发包裹脸庞（自然隔离暖背景墙）+ 冰蓝冷阴影
        for y in 20..248 {
            for x in 105..295 {
                img.put_pixel(x, y, Rgba([244, 248, 252, 255]));
            }
        }
        for y in 30..110 {
            for x in 115..155 {
                img.put_pixel(x, y, Rgba([168, 196, 224, 255]));
            }
        }
        // 中部浅桃白肌脸庞 + 偏灰面侧阴影（绝不可染成 5 灰绿）
        for y in 115..235 {
            for x in 140..260 {
                img.put_pixel(x, y, Rgba([246, 224, 208, 255]));
            }
        }
        for y in 180..225 {
            for x in 145..175 {
                img.put_pixel(x, y, Rgba([186, 194, 188, 255]));
            }
        }
        // 双眼与微笑唇线
        for y in 150..172 {
            for x in 162..182 {
                img.put_pixel(x, y, Rgba([28, 42, 86, 255]));
            }
            for x in 218..238 {
                img.put_pixel(x, y, Rgba([28, 42, 86, 255]));
            }
        }
        for x in 188..212 {
            img.put_pixel(x, 206, Rgba([92, 54, 48, 255]));
        }

        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        opts.compose.right_margin = 0.0;
        let draft = compile_cel_draft(&img, &opts);
        assert!(draft.face.is_some(), "face must be detected");

        let skin_reg = draft
            .regions
            .iter()
            .filter(|r| r.slot == zx_core::palette::ColorSlot::Skin)
            .max_by_key(|r| r.area)
            .expect("fair peach skin region must exist");
        assert_eq!(
            draft.recipes[skin_reg.recipe_idx].base_idx, 17,
            "fair peach skin [246, 224, 208] must anchor to 17 (象牙白), not 12 (米黄)"
        );

        // 严禁面部/肤影/白发阴影出现 5 灰绿污染
        assert!(
            draft.regions.iter().all(|r| {
                let b = draft.recipes[r.recipe_idx].base_idx;
                !(b == 5
                    && matches!(
                        r.slot,
                        zx_core::palette::ColorSlot::Skin
                            | zx_core::palette::ColorSlot::SkinShadow
                            | zx_core::palette::ColorSlot::HairBase
                            | zx_core::palette::ColorSlot::HairShadow
                    ))
            }),
            "5 (灰绿) must be forbidden in Skin/SkinShadow/white hair shadows"
        );

        // 空间约束：背景暖墙绝不可误标为 ColorSlot::Skin，Skin 总包围盒应紧致围绕人脸
        let face_ref = draft.face.as_ref().unwrap();
        let fbox = face_ref.face_box;
        for r in draft
            .regions
            .iter()
            .filter(|r| matches!(r.slot, zx_core::palette::ColorSlot::Skin | zx_core::palette::ColorSlot::SkinShadow))
        {
            assert!(
                r.bbox[0] >= fbox[0].saturating_sub(140)
                    && r.bbox[2] <= fbox[2] + 140
                    && r.bbox[1] >= fbox[1].saturating_sub(60),
                "ColorSlot::Skin region {:?} spilled outside face/neck envelope {:?}",
                r.bbox,
                fbox
            );
        }

        // P1-1 回归校验：eye_box 外扩边缘上的正常肤色绝不可在 lineart_mask 形成矩形“眼镜框”暗线稿污染，
        // 且原图均匀皮肤边缘必须继续保留为 Skin（不得误归入 HairBase / Lineart）。
        for eb in [face_ref.left_eye, face_ref.right_eye].into_iter().flatten() {
            let [ex0, ey0, ex1, ey1] = eb;
            let mut perimeter_skin_px = 0usize;
            let mut false_frame_lineart_px = 0usize;
            let mut false_frame_hair_px = 0usize;
            for py in ey0.saturating_sub(1)..=(ey1 + 1).min(959) {
                for px in ex0.saturating_sub(1)..=(ex1 + 1).min(1279) {
                    let on_border = px <= ex0 + 1 || px + 2 >= ex1 || py <= ey0 + 1 || py + 2 >= ey1;
                    if !on_border {
                        continue;
                    }
                    let orig_p = draft.canvas_rgba.get_pixel(px, py).0;
                    let orig_lum = 0.299 * orig_p[0] as f32 + 0.587 * orig_p[1] as f32 + 0.114 * orig_p[2] as f32;
                    let is_uniform_skin = orig_lum >= 210.0 && orig_p[0] as i32 - orig_p[2] as i32 >= 18;
                    if !is_uniform_skin {
                        continue;
                    }
                    perimeter_skin_px += 1;
                    let idx = (py as usize) * 1280 + (px as usize);
                    if draft.lineart_mask[idx] >= 120 {
                        false_frame_lineart_px += 1;
                    }
                    let rid = draft.label_map[idx];
                    if rid >= 0 && draft.regions[rid as usize].slot == zx_core::palette::ColorSlot::HairBase {
                        false_frame_hair_px += 1;
                    }
                }
            }
            assert!(perimeter_skin_px >= 20, "expected uniform skin around eye_box {:?}", eb);
            assert_eq!(
                false_frame_lineart_px, 0,
                "eye_box {:?} outer skin perimeter polluted lineart_mask (false glasses frame)",
                eb
            );
            assert_eq!(
                false_frame_hair_px, 0,
                "eye_box {:?} outer skin perimeter collapsed into HairBase",
                eb
            );
        }

        // 2. 显著偏黄暗小麦肌 [218, 198, 168]（lum=200.5 < 216, green_bias=30 > 18）-> 选用 12 米黄
        let mut wheat_img = RgbaImage::from_pixel(400, 300, Rgba([240, 245, 250, 255]));
        for y in 40..250 {
            for x in 120..280 {
                wheat_img.put_pixel(x, y, Rgba([218, 198, 168, 255]));
            }
        }
        for y in 110..136 {
            for x in 155..178 {
                wheat_img.put_pixel(x, y, Rgba([32, 28, 24, 255]));
            }
            for x in 222..245 {
                wheat_img.put_pixel(x, y, Rgba([32, 28, 24, 255]));
            }
        }
        let wheat_draft = compile_cel_draft(&wheat_img, &opts);
        let wheat_skin = wheat_draft
            .regions
            .iter()
            .filter(|r| r.slot == zx_core::palette::ColorSlot::Skin)
            .max_by_key(|r| r.area)
            .expect("wheat skin region");
        assert_eq!(
            wheat_draft.recipes[wheat_skin.recipe_idx].base_idx, 12,
            "dark wheat skin [218, 198, 168] should map to 12 (米黄)"
        );
    }

    #[test]
    fn test_pure_rust_multiscale_eyes_smile_mouth_and_anti_hallucination() {
        // 1. 倾斜约 16° 人脸 + 浅青蓝虹膜 + 瞳孔/高光 + 腮红 + 1.5px 深棕微笑唇弧（纯 Rust 零 ONNX）
        let mut canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        let mut fg_mask = vec![255u8; 1280 * 960];
        let cx = 640.0f32;
        let cy = 470.0f32;
        let theta = 16.0f32.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());

        for y in 200..760u32 {
            for x in 380..900u32 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let lx = dx * ct + dy * st;
                let ly = -dx * st + dy * ct;
                if (lx / 185.0).powi(2) + (ly / 205.0).powi(2) <= 1.0 {
                    canvas.put_pixel(x, y, Rgba([250, 232, 220, 255]));
                }
            }
        }
        // 倾斜局部坐标系下的左右眼（含眼白 + 浅青虹膜 + 深瞳孔 + 高光点）、脸颊腮红与微笑细唇线
        for y in 200..760u32 {
            for x in 380..900u32 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let lx = dx * ct + dy * st;
                let ly = -dx * st + dy * ct;

                for &ex in &[-74.0f32, 74.0f32] {
                    let ey = -28.0f32;
                    let edx = (lx - ex) / 30.0;
                    let edy = (ly - ey) / 22.0;
                    if edx * edx + edy * edy <= 1.0 {
                        canvas.put_pixel(x, y, Rgba([250, 252, 255, 255]));
                    }
                    let id2 = (lx - ex).powi(2) + (ly - ey).powi(2);
                    if id2 <= 18.0 * 18.0 {
                        canvas.put_pixel(x, y, Rgba([135, 206, 232, 255])); // 浅青蓝虹膜
                    }
                    if id2 <= 8.0 * 8.0 {
                        canvas.put_pixel(x, y, Rgba([28, 36, 48, 255])); // 瞳孔
                    }
                    if (lx - (ex - 6.0)).powi(2) + (ly - (ey - 7.0)).powi(2) <= 4.0 * 4.0 {
                        canvas.put_pixel(x, y, Rgba([255, 255, 255, 255])); // 高光
                    }
                    if (ly - (ey - 20.0)).abs() <= 2.2 && (lx - ex).abs() <= 28.0 {
                        canvas.put_pixel(x, y, Rgba([38, 30, 32, 255])); // 上睫毛线
                    }
                }
                // 脸颊腮红
                for &bx in &[-88.0f32, 88.0f32] {
                    if ((lx - bx) / 28.0).powi(2) + ((ly - 32.0) / 16.0).powi(2) <= 1.0 {
                        canvas.put_pixel(x, y, Rgba([242, 184, 180, 255]));
                    }
                }
                // 1.5px 细微笑唇弧
                let smile_y = 86.0 - 0.008 * lx * lx;
                if lx.abs() <= 32.0 && (ly - smile_y).abs() <= 1.5 {
                    canvas.put_pixel(x, y, Rgba([82, 46, 44, 255]));
                }
            }
        }

        let face_feat = detect_face_features_pure_rust(&canvas, &fg_mask, [0, 0, 1280, 960])
            .expect("pure rust must detect tilted pale-iris face");
        let le = face_feat.left_eye.expect("left eye must be detected");
        let re = face_feat.right_eye.expect("right eye must be detected");
        let mb = face_feat.mouth_box.expect("thin smile mouth_box must be detected");
        assert!(
            face_feat.eye_tilt_deg > 6.0 && face_feat.eye_tilt_deg < 28.0,
            "tilted face should report positive tilt ~16°, got {:.2}",
            face_feat.eye_tilt_deg
        );
        let lcy = 0.5 * (le[1] + le[3]) as f32;
        let rcy = 0.5 * (re[1] + re[3]) as f32;
        assert!(rcy > lcy + 12.0, "right eye should be lower than left eye under +16° tilt");
        let mcx = 0.5 * (mb[0] + mb[2]) as f32;
        let mcy = 0.5 * (mb[1] + mb[3]) as f32;
        // 旋转后局部 (0, 82) 在画布约 (640 - 82*sin16°, 470 + 82*cos16°) ≈ (617, 549)
        assert!(
            (mcx - 617.0).abs() < 42.0 && (mcy - 549.0).abs() < 42.0,
            "mouth_box center ({:.1}, {:.1}) should lock onto tilted thin smile line ~(617, 549)",
            mcx,
            mcy
        );

        let mut draft = compile_cel_draft(&canvas, &DraftOptions::default());
        draft.face = Some(face_feat);
        let guide = build_face_guidance(&draft);
        assert!(guide.feature_rois.iter().all(|r| r.weight_mul <= 110.0 && r.min_prim_px >= 10.0));
        assert!(guide.feature_rois.iter().any(|r| r.name == "left_eye" && (60.0..=110.0).contains(&r.weight_mul)));
        assert!(guide.feature_rois.iter().any(|r| r.name == "mouth" && (45.0..=78.0).contains(&r.weight_mul)));

        // 2. 蒙眼带防幻觉：纯黑蒙眼横跨上半脸绝不可误报双眼
        let mut bf_canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        for y in 220..740u32 {
            for x in 420..860u32 {
                bf_canvas.put_pixel(x, y, Rgba([248, 226, 214, 255]));
            }
        }
        for y in 360..460u32 {
            for x in 410..870u32 {
                bf_canvas.put_pixel(x, y, Rgba([24, 28, 32, 255]));
            }
        }
        for x in 605..675u32 {
            for y in 580..585u32 {
                bf_canvas.put_pixel(x, y, Rgba([165, 65, 70, 255]));
            }
        }
        if let Some(bf_feat) = detect_face_features_pure_rust(&bf_canvas, &fg_mask, [0, 0, 1280, 960]) {
            assert!(
                bf_feat.left_eye.is_none() && bf_feat.right_eye.is_none(),
                "blindfolded dark band must NEVER hallucinate eyes: {:?}",
                bf_feat
            );
        }

        // 3. 无特征纯色剪影防幻觉
        let mut sil_canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        for y in 240..720u32 {
            for x in 440..840u32 {
                sil_canvas.put_pixel(x, y, Rgba([248, 228, 216, 255]));
            }
        }
        fg_mask.fill(255);
        assert!(
            detect_face_features_pure_rust(&sil_canvas, &fg_mask, [0, 0, 1280, 960]).is_none(),
            "featureless silhouette must not hallucinate face/eyes"
        );
    }

    #[test]
    fn test_hrnet_blindfold_gate_clears_eyes_and_keeps_mouth() {
        // P1-2 回归校验：模拟 HRNet ONNX 在蒙眼图（如五条悟眼罩）输出高置信度左右眼坐标时，
        // apply_hrnet_blindfold_gate 必须清空 left_eye / right_eye 为 None，同时保留 face_box 与 mouth_box。
        let mut bf_canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        let fg_mask = vec![255u8; 1280 * 960];
        for y in 200..740u32 {
            for x in 420..860u32 {
                bf_canvas.put_pixel(x, y, Rgba([248, 226, 214, 255]));
            }
        }
        // 横贯双眼的纯黑蒙眼带
        for y in 360..460u32 {
            for x in 410..870u32 {
                bf_canvas.put_pixel(x, y, Rgba([24, 28, 32, 255]));
            }
        }
        // 微笑嘴部
        for x in 600..680u32 {
            for y in 578..583u32 {
                bf_canvas.put_pixel(x, y, Rgba([150, 62, 66, 255]));
            }
        }

        let mut hrnet_bf = FaceFeatures {
            face_box: [420, 220, 860, 740],
            left_eye: Some([485, 375, 585, 445]),
            right_eye: Some([695, 375, 795, 445]),
            mouth_box: Some([590, 550, 690, 610]),
            nose_pt: Some([640.0, 495.0]),
            eye_tilt_deg: 0.0,
            source: "hrnet_onnx".to_string(),
        };
        depth_planner::apply_hrnet_blindfold_gate(&bf_canvas, &fg_mask, &mut hrnet_bf);
        assert!(hrnet_bf.left_eye.is_none(), "hrnet blindfold gate must clear left_eye");
        assert!(hrnet_bf.right_eye.is_none(), "hrnet blindfold gate must clear right_eye");
        assert!(hrnet_bf.mouth_box.is_some(), "hrnet blindfold gate must preserve mouth_box");

        // 睁眼对照组：真实眼白 + 深色虹膜/瞳孔 + 肤色鼻梁不可被误拦截
        let mut open_canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        for y in 200..740u32 {
            for x in 420..860u32 {
                open_canvas.put_pixel(x, y, Rgba([248, 226, 214, 255]));
            }
        }
        for &(ecx, ecy) in &[(535i32, 410i32), (745i32, 410i32)] {
            for dy in -22i32..=22 {
                for dx in -32i32..=32 {
                    if (dx as f32 / 32.0).powi(2) + (dy as f32 / 22.0).powi(2) <= 1.0 {
                        open_canvas.put_pixel((ecx + dx) as u32, (ecy + dy) as u32, Rgba([250, 252, 255, 255]));
                    }
                    if dx * dx + dy * dy <= 16 * 16 {
                        open_canvas.put_pixel((ecx + dx) as u32, (ecy + dy) as u32, Rgba([32, 92, 168, 255]));
                    }
                    if dx * dx + dy * dy <= 7 * 7 {
                        open_canvas.put_pixel((ecx + dx) as u32, (ecy + dy) as u32, Rgba([20, 24, 28, 255]));
                    }
                }
            }
        }
        let mut hrnet_open = FaceFeatures {
            face_box: [420, 220, 860, 740],
            left_eye: Some([485, 375, 585, 445]),
            right_eye: Some([695, 375, 795, 445]),
            mouth_box: Some([590, 550, 690, 610]),
            nose_pt: Some([640.0, 495.0]),
            eye_tilt_deg: 0.0,
            source: "hrnet_onnx".to_string(),
        };
        depth_planner::apply_hrnet_blindfold_gate(&open_canvas, &fg_mask, &mut hrnet_open);
        assert!(hrnet_open.left_eye.is_some(), "open eye must NOT be cleared by blindfold gate");
        assert!(hrnet_open.right_eye.is_some(), "open eye must NOT be cleared by blindfold gate");
    }

    #[test]
    fn test_face_box_neck_corridor_no_rectangular_lineart_artifact() {
        // 验证均匀肤色跨越 face_box / neck_corridor 矩形边界时，Step 6.2 绝不写入 1px 人工矩形框线稿
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([28, 65, 110, 255]));
        // 宽广连续无描边暖肤脸+颈+胸（故意宽于 face_box 与 neck_corridor，确保皮肤跨越矩形人工边）
        for y in 40..280 {
            for x in 105..295 {
                img.put_pixel(x, y, Rgba([248, 228, 214, 255]));
            }
        }
        // 双眼确保触发人脸锚点
        for y in 95..118 {
            for x in 155..178 {
                img.put_pixel(x, y, Rgba([25, 38, 74, 255]));
            }
            for x in 222..245 {
                img.put_pixel(x, y, Rgba([25, 38, 74, 255]));
            }
        }
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        opts.compose.right_margin = 0.0;
        let draft = compile_cel_draft(&img, &opts);
        let f = draft.face.as_ref().expect("face must be detected");
        let [fx0, fy0, fx1, fy1] = f.face_box;
        let fw = fx1.saturating_sub(fx0);
        let fh = fy1.saturating_sub(fy0);
        let ny1 = (fy1 + (fh * 72) / 100).min(959);
        let nx0 = fx0 + fw / 10;
        let nx1 = fx1.saturating_sub(fw / 10);

        // 检查 face_box 与 neck_corridor 矩形边缘上原图为均匀暖肤的区域，绝不可出现 lineart_mask >= 120
        let mut checked_skin_border = 0usize;
        let mut false_rect_line = 0usize;
        for &(x_line, y_range_start, y_range_end) in &[(fx0, fy0, fy1), (fx1, fy0, fy1), (nx0, fy1, ny1), (nx1, fy1, ny1)] {
            for py in y_range_start..y_range_end {
                for px in x_line.saturating_sub(1)..=(x_line + 1).min(1279) {
                    let p = draft.canvas_rgba.get_pixel(px, py).0;
                    if p[0] >= 240 && p[1] >= 218 && p[2] >= 200 && p[0] as i32 - p[2] as i32 >= 20 {
                        checked_skin_border += 1;
                        if draft.lineart_mask[(py as usize) * 1280 + (px as usize)] >= 120 {
                            false_rect_line += 1;
                        }
                    }
                }
            }
        }
        for &(y_line, x_range_start, x_range_end) in &[(fy1, fx0, fx1), (ny1, nx0, nx1)] {
            for px in x_range_start..x_range_end {
                for py in y_line.saturating_sub(1)..=(y_line + 1).min(959) {
                    let p = draft.canvas_rgba.get_pixel(px, py).0;
                    if p[0] >= 240 && p[1] >= 218 && p[2] >= 200 && p[0] as i32 - p[2] as i32 >= 20 {
                        checked_skin_border += 1;
                        if draft.lineart_mask[(py as usize) * 1280 + (px as usize)] >= 120 {
                            false_rect_line += 1;
                        }
                    }
                }
            }
        }
        assert!(checked_skin_border >= 50, "expected uniform skin crossing face/neck boundary");
        assert_eq!(
            false_rect_line, 0,
            "uniform skin crossing face_box/neck_corridor boundary must NEVER write 1px lineart box"
        );
    }

    #[test]
    fn test_hrnet_closed_eyes_and_sclera_gate() {
        // 1. 构造闭眼 >< 暖浅桃肤脸庞（无眼白、无彩色虹膜、仅细斜暗线 ><）：
        //    模拟 HRNet ONNX 给出左右眼框，apply_hrnet_blindfold_gate 必须清空双眼为 None
        let mut closed_canvas = RgbaImage::from_pixel(1280, 960, Rgba([244, 247, 252, 255]));
        let fg_mask = vec![255u8; 1280 * 960];
        for y in 200..740u32 {
            for x in 400..880u32 {
                closed_canvas.put_pixel(x, y, Rgba([250, 232, 222, 255]));
            }
        }
        // 左眼 '>' 与右眼 '<' 细暗线（仅 2px 线宽）
        for t in -16i32..=16i32 {
            let ly = (410 + t) as u32;
            let lx = (545 - t.abs()) as u32;
            for dx in 0..3u32 {
                closed_canvas.put_pixel(lx + dx, ly, Rgba([58, 36, 34, 255]));
            }
            let rx = (735 + t.abs()) as u32;
            for dx in 0..3u32 {
                closed_canvas.put_pixel(rx + dx, ly, Rgba([58, 36, 34, 255]));
            }
        }
        // 微笑嘴部
        for x in 600..680u32 {
            for y in 578..582u32 {
                closed_canvas.put_pixel(x, y, Rgba([150, 62, 66, 255]));
            }
        }

        let mut hrnet_closed = FaceFeatures {
            face_box: [400, 200, 880, 740],
            left_eye: Some([490, 375, 580, 445]),
            right_eye: Some([700, 375, 790, 445]),
            mouth_box: Some([590, 550, 690, 610]),
            nose_pt: Some([640.0, 495.0]),
            eye_tilt_deg: 0.0,
            source: "hrnet_onnx".to_string(),
        };
        depth_planner::apply_hrnet_blindfold_gate(&closed_canvas, &fg_mask, &mut hrnet_closed);
        assert!(hrnet_closed.left_eye.is_none(), ">< closed left_eye must be cleared");
        assert!(hrnet_closed.right_eye.is_none(), ">< closed right_eye must be cleared");
        assert!(hrnet_closed.mouth_box.is_some(), ">< closed eyes must preserve mouth_box");

        // 2. 验证严紧后的 is_eye_sclera 绝不把暖浅桃肤色误归为 HairBase / 眼白竖带
        let mut opts = DraftOptions::default();
        opts.compose.bg_mode = BgMode::Keep;
        opts.compose.layout = LayoutMode::Fit;
        opts.compose.right_margin = 0.0;
        let draft = compile_cel_draft(&closed_canvas, &opts);
        let false_white_in_face: usize = draft
            .regions
            .iter()
            .filter(|r| {
                r.slot == zx_core::palette::ColorSlot::HairBase
                    && r.bbox[0] >= 440
                    && r.bbox[2] <= 840
                    && r.bbox[1] >= 260
                    && r.bbox[3] <= 660
            })
            .map(|r| r.area)
            .sum();
        assert_eq!(false_white_in_face, 0, "warm fair skin near closed eyes must not turn into white strips");
    }

    #[test]
    fn test_has_open_eye_evidence_rejects_2_ellipse_silhouette_and_keeps_real_eye() {
        // 1. 构造无五官 2-ellipse 剪影（浅白灰背景 [245,248,252] + 深蓝大椭圆 [24,68,118] + 桃色椭圆 [244,224,214]）：
        //    模拟 hrnet_onnx 幻觉框落在“白背景 vs 深蓝头发外边缘”上，has_open_eye_evidence 必须返回 false
        let mut sil = RgbaImage::from_pixel(1280, 960, Rgba([245, 248, 252, 255]));
        let fg_mask = vec![255u8; 1280 * 960];
        for y in 80..880i32 {
            for x in 280..1000i32 {
                let dx = (x - 640) as f32 / 310.0;
                let dy = (y - 500) as f32 / 370.0;
                if dx * dx + dy * dy <= 1.0 {
                    sil.put_pixel(x as u32, y as u32, Rgba([24, 68, 118, 255]));
                }
                let hdx = (x - 640) as f32 / 192.0;
                let hdy = (y - 390) as f32 / 216.0;
                if hdx * hdx + hdy * hdy <= 1.0 {
                    sil.put_pixel(x as u32, y as u32, Rgba([244, 224, 214, 255]));
                }
            }
        }
        // 幻觉框 1：跨越上部深蓝头发与外部白背景（白背景=假眼白，深蓝头发=假虹膜）
        assert!(
            !depth_planner::has_open_eye_evidence(&sil, &fg_mask, [520, 100, 630, 190]),
            "outer hair-vs-white-bg border box must be rejected by skin enclosure gate"
        );
        // 幻觉框 2：跨越侧边深蓝头发与外部白背景
        assert!(
            !depth_planner::has_open_eye_evidence(&sil, &fg_mask, [295, 360, 405, 450]),
            "side hair-vs-white-bg border box must be rejected"
        );

        // 2. 真眼对照组：桃色面部内的真实睁眼（含眼白+蓝色虹膜+深瞳孔+下方暖肤包围）必须稳健返回 true
        let mut real_eye = RgbaImage::from_pixel(1280, 960, Rgba([245, 248, 252, 255]));
        for y in 200..740u32 {
            for x in 420..860u32 {
                real_eye.put_pixel(x, y, Rgba([248, 226, 214, 255]));
            }
        }
        for dy in -22i32..=22 {
            for dx in -32i32..=32 {
                if (dx as f32 / 32.0).powi(2) + (dy as f32 / 22.0).powi(2) <= 1.0 {
                    real_eye.put_pixel((535 + dx) as u32, (410 + dy) as u32, Rgba([250, 252, 255, 255]));
                }
                if dx * dx + dy * dy <= 16 * 16 {
                    real_eye.put_pixel((535 + dx) as u32, (410 + dy) as u32, Rgba([32, 92, 168, 255]));
                }
                if dx * dx + dy * dy <= 7 * 7 {
                    real_eye.put_pixel((535 + dx) as u32, (410 + dy) as u32, Rgba([20, 24, 28, 255]));
                }
            }
        }
        assert!(
            depth_planner::has_open_eye_evidence(&real_eye, &fg_mask, [485, 375, 585, 445]),
            "real open eye surrounded by skin must return true"
        );

        // 3. 完整 compile_cel_draft 对抗探针原图（640x480 2-ellipse 剪影 + Keep + Fit），确保 hrnet_onnx 路径下也绝不误报眼睛！
        let mut smooth_img = RgbaImage::from_pixel(640, 480, Rgba([245, 248, 252, 255]));
        for y in 40..440i32 {
            for x in 140..500i32 {
                let dx = (x - 320) as f64 / 155.0;
                let dy = (y - 250) as f64 / 185.0;
                if dx * dx + dy * dy <= 1.0 {
                    smooth_img.put_pixel(x as u32, y as u32, Rgba([24, 68, 118, 255]));
                }
                let hdx = (x - 320) as f64 / 96.0;
                let hdy = (y - 195) as f64 / 108.0;
                if hdx * hdx + hdy * hdy <= 1.0 {
                    smooth_img.put_pixel(x as u32, y as u32, Rgba([244, 224, 214, 255]));
                }
            }
        }
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = BgMode::Keep;
        dopts.compose.layout = LayoutMode::Fit;
        dopts.compose.right_margin = 0.0;
        let sdraft = compile_cel_draft(&smooth_img, &dopts);
        if let Some(ref sf) = sdraft.face {
            assert!(
                sf.left_eye.is_none() && sf.right_eye.is_none(),
                "2-ellipse silhouette full compile_cel_draft must report no eyes, got {:?}",
                sf
            );
        }
    }

    #[test]
    #[ignore]
    fn verify_real_pure_rust_ms1() {
        use std::path::Path;
        let cases: &[(&str, &str, BgMode, LayoutMode, bool)] = &[
            (
                "0ebf15fc",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg",
                BgMode::Keep,
                LayoutMode::Fit,
                true,
            ),
            (
                "21ad9f66",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618601595_21ad9f66.jpg",
                BgMode::Keep,
                LayoutMode::Fit,
                true,
            ),
            (
                "4cb56b46",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798550418242_4cb56b46.jpg",
                BgMode::Transparent,
                LayoutMode::Center,
                true,
            ),
            (
                "d619d6e9",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798552588723_d619d6e9.jpg",
                BgMode::Transparent,
                LayoutMode::Center,
                true,
            ),
            (
                "76f5d2fe_closed",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618035368_76f5d2fe.jpg",
                BgMode::Keep,
                LayoutMode::Fit,
                false,
            ),
        ];

        for &(tag, path, bg_mode, layout, expect_features) in cases {
            let p = Path::new(path);
            if !p.is_file() {
                continue;
            }
            let img = image::open(p).unwrap().to_rgba8();
            let mut cfg = ComposeConfig::default();
            cfg.bg_mode = bg_mode;
            cfg.layout = layout;
            cfg.right_margin = 0.0;
            let mat = extract_foreground_and_compose(&img, &cfg, None);
            let feat = detect_face_features_pure_rust(&mat.canvas_rgba, &mat.fg_mask, mat.fg_bbox);
            println!("[PURE_RUST_FACE {tag}] {:?}", feat);
            if expect_features {
                let f = feat.expect("must detect face");
                assert!(f.left_eye.is_some() && f.right_eye.is_some(), "{tag} missing eye(s): {:?}", f);
                assert!(f.mouth_box.is_some(), "{tag} missing mouth: {:?}", f);

                let mut dopts = DraftOptions::default();
                dopts.compose.bg_mode = bg_mode;
                dopts.compose.layout = layout;
                dopts.compose.right_margin = 0.0;
                let draft = compile_cel_draft(&img, &dopts);
                let mut skin_bbox = [u32::MAX, u32::MAX, 0u32, 0u32];
                let mut skin_top_idx = None;
                let mut skin_top_area = 0usize;
                for r in &draft.regions {
                    if matches!(r.slot, zx_core::palette::ColorSlot::Skin | zx_core::palette::ColorSlot::SkinShadow) {
                        skin_bbox[0] = skin_bbox[0].min(r.bbox[0]);
                        skin_bbox[1] = skin_bbox[1].min(r.bbox[1]);
                        skin_bbox[2] = skin_bbox[2].max(r.bbox[2]);
                        skin_bbox[3] = skin_bbox[3].max(r.bbox[3]);
                        if r.slot == zx_core::palette::ColorSlot::Skin && r.area > skin_top_area {
                            skin_top_area = r.area;
                            skin_top_idx = Some(draft.recipes[r.recipe_idx].base_idx);
                        }
                        assert_ne!(draft.recipes[r.recipe_idx].base_idx, 5, "{tag} skin has 5 灰绿");
                    }
                }
                println!("[PURE_RUST_SKIN {tag}] skin_base={:?}, skin_bbox={:?}, face_box={:?}", skin_top_idx, skin_bbox, f.face_box);
                assert_eq!(skin_top_idx, Some(17), "{tag} fair skin must anchor to 17 (象牙白)");
                // 同步验证完整 compile_cel_draft（含已探测到的 hrnet_onnx 门控）不会误杀 4 张主力睁眼图，且扩展人脸区无 5 灰绿脏块
                let df = draft.face.as_ref().expect("full compile_cel_draft must detect face");
                assert!(
                    df.left_eye.is_some() && df.right_eye.is_some(),
                    "{tag} full compile_cel_draft (with hrnet gate) lost open eye(s): {:?}",
                    df
                );
                let [fx0, fy0, fx1, fy1] = df.face_box;
                let mut sage_in_face_px = 0usize;
                for y in fy0.saturating_sub(16)..(fy1 + 16).min(960) {
                    for x in fx0.saturating_sub(16)..(fx1 + 16).min(1280) {
                        let rid = draft.label_map[(y as usize) * 1280 + (x as usize)];
                        if rid >= 0 {
                            let reg = &draft.regions[rid as usize];
                            if draft.recipes[reg.recipe_idx].base_idx == 5 && !reg.is_bg_band {
                                sage_in_face_px += 1;
                            }
                        }
                    }
                }
                assert_eq!(sage_in_face_px, 0, "{tag} expanded face_box must have zero 5 (灰绿) contamination");
            } else {
                if let Some(ref f) = feat {
                    assert!(
                        f.left_eye.is_none() && f.right_eye.is_none(),
                        "{tag} (closed eyes) pure rust must NOT hallucinate open eyes: {:?}",
                        f
                    );
                }
                let mut dopts = DraftOptions::default();
                dopts.compose.bg_mode = bg_mode;
                dopts.compose.layout = layout;
                dopts.compose.right_margin = 0.0;
                let draft = compile_cel_draft(&img, &dopts);
                if let Some(ref df) = draft.face {
                    assert!(
                        df.left_eye.is_none() && df.right_eye.is_none(),
                        "{tag} (closed eyes) full compile_cel_draft (hrnet gate) must NOT hallucinate open eyes: {:?}",
                        df
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn verify_real_drafts_r4() {
        use std::collections::BTreeMap;
        use std::fmt::Write as _;
        let out_dir = std::path::Path::new(
            r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\draft_check_r4",
        );
        std::fs::create_dir_all(out_dir).unwrap();
        let cases: &[(&str, &str, BgMode)] = &[
            (
                "4cb56b46_trans",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798550418242_4cb56b46.jpg",
                BgMode::Transparent,
            ),
            (
                "d619d6e9_trans",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798552588723_d619d6e9.jpg",
                BgMode::Transparent,
            ),
            (
                "21ad9f66_keep",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618601595_21ad9f66.jpg",
                BgMode::Keep,
            ),
            (
                "0ebf15fc_keep",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg",
                BgMode::Keep,
            ),
            (
                "gojo_keep",
                r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\gojo_ref_4x3.jpg",
                BgMode::Keep,
            ),
            (
                "whale_keep",
                r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\whale_ref_4x3.jpg",
                BgMode::Keep,
            ),
        ];

        let mut report = String::new();
        for &(tag, path, bg_mode) in cases {
            let img = image::open(path).expect(path).to_rgba8();
            let mut opts = DraftOptions::default();
            opts.compose.bg_mode = bg_mode;
            opts.compose.layout = LayoutMode::Fit;
            opts.compose.right_margin = 0.0;
            let draft = compile_cel_draft(&img, &opts);
            draft
                .cel_preview_rgba
                .save(out_dir.join(format!("{tag}_draft_cel.png")))
                .unwrap();

            let mut color_px: BTreeMap<usize, usize> = BTreeMap::new();
            let mut skin_bases = Vec::new();
            let mut ang_lt35 = 0usize;
            let mut ang_mid = 0usize;
            let mut ang_ge55 = 0usize;
            let mut bg_band_cnt = 0usize;
            let mut small_bg_band_cnt = 0usize;
            let mut wm_suspicious = 0usize;
            for r in &draft.regions {
                let bi = draft.recipes[r.recipe_idx].base_idx;
                *color_px.entry(bi).or_insert(0) += r.area;
                if r.slot == zx_core::palette::ColorSlot::Skin {
                    skin_bases.push((bi, r.area));
                }
                if !r.is_lineart && r.area >= 40 {
                    if r.angularity < 0.35 {
                        ang_lt35 += 1;
                    } else if r.angularity < 0.55 {
                        ang_mid += 1;
                    } else {
                        ang_ge55 += 1;
                    }
                }
                if r.is_bg_band {
                    bg_band_cnt += 1;
                    if r.area <= 22_000 {
                        small_bg_band_cnt += 1;
                    }
                }
                if bg_mode == BgMode::Keep
                    && !r.is_bg_band
                    && r.area >= 20
                    && r.area < 550
                    && (bi == 18 || bi == 17 || bi == 19)
                {
                    let bw = r.bbox[2].saturating_sub(r.bbox[0]);
                    let bh = r.bbox[3].saturating_sub(r.bbox[1]);
                    if bw <= 52 && bh <= 40 {
                        wm_suspicious += 1;
                    }
                }
            }
            skin_bases.sort_by(|a, b| b.1.cmp(&a.1));
            let left_col_rgb = draft.cel_preview_rgba.get_pixel(2, 480).0;
            let inner_col_rgb = draft.cel_preview_rgba.get_pixel(40, 480).0;
            let _ = writeln!(
                report,
                "=== {tag} ===\n  colors({}): {:?}\n  skin_top3: {:?}\n  ang(<0.35 / 0.35..0.55 / >=0.55): {ang_lt35} / {ang_mid} / {ang_ge55}\n  bg_band(tot/small): {bg_band_cnt} / {small_bg_band_cnt}, wm_suspicious: {wm_suspicious}\n  left_x2: {:?} vs x40: {:?}",
                color_px.len(),
                color_px,
                &skin_bases[..skin_bases.len().min(3)],
                left_col_rgb,
                inner_col_rgb,
            );
        }
        println!("{report}");
        std::fs::write(out_dir.join("summary.txt"), &report).unwrap();
    }
}

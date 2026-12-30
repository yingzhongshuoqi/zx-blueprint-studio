//! 《诛仙绘境》视觉解析、智能抠图、画师赛璐璐色稿编译与语义 Z 轴分层引擎。

pub mod cel_compiler;
pub mod depth_planner;
pub mod face_artisan;
pub mod matting;

pub use cel_compiler::{
    compile_cel_draft, compile_cel_draft_with_unify, CelDraft, CelRegion, ColorRecipe,
    ColorSlotSummary, DraftOptions, LineartStyle, SolverMode,
};
pub use depth_planner::{detect_face_features, plan_depth_order, DepthPlan, FaceFeatures, LayerPlan, TriMask};
pub use face_artisan::{generate_face_vectors, ArtisanSticker, FaceVectorBundle};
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
    }
}

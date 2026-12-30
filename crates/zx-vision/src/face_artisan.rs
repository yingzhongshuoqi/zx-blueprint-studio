//! 五官解剖矢量专精（`face_artisan`）：
//! - 眼睛分层矢量构建：眼白 → 虹膜底色 → 虹膜亮部 → 瞳孔 → 上睫毛弯弧 → 纯白高光点 → 眉毛
//! - 嘴巴与鼻子：洁净暖深红/樱粉弯弧，压入共享肤色罩色层下方，严禁五角星/心形与冷白胶布贴片！

use crate::cel_compiler::CelDraft;
use zx_core::palette::{
    find_nearest_palette_idx, ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H,
    CANVAS_W, PALETTE_IDS, SHAPE_ELLIPSE, SHAPE_RECT,
};

/// 单张带完整语义元数据的画师矢量贴纸。
#[derive(Debug, Clone)]
pub struct ArtisanSticker {
    pub sticker: Sticker,
    pub meta: SemanticLayerMeta,
}

/// 五官矢量分组产物（分为压在肤色罩层下的嘴/鼻微线 与 位于罩层上的眉眼高光层）。
#[derive(Debug, Clone, Default)]
pub struct FaceVectorBundle {
    pub under_glaze: Vec<ArtisanSticker>,
    pub eyes_and_brows: Vec<ArtisanSticker>,
}

fn make_meta(
    name: impl Into<String>,
    group: SemanticGroup,
    slot: ColorSlot,
    role: &str,
) -> SemanticLayerMeta {
    SemanticLayerMeta {
        id: format!("face_{role}"),
        name: name.into(),
        group,
        color_slot: slot,
        visible: true,
        locked: false,
        is_glaze: false,
        role: role.to_string(),
    }
}

/// 对点云拟合主轴中心、宽高与旋转角（PCA）。
fn fit_oriented_ellipse(pts: &[(f32, f32)], min_w: f64, min_h: f64) -> Option<(f64, f64, f64, f64, i32)> {
    if pts.len() < 4 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0 as f64).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1 as f64).sum::<f64>() / n;
    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &(x, y) in pts {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    cxx /= n;
    cyy /= n;
    cxy /= n;

    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let c = theta.cos();
    let s = theta.sin();

    // 按主轴投影的分位跨度确定紧致宽高（避免离群 1px 拉大尺寸）
    let mut us: Vec<f64> = Vec::with_capacity(pts.len());
    let mut vs: Vec<f64> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        us.push(dx * c + dy * s);
        vs.push(-dx * s + dy * c);
    }
    us.sort_by(|a, b| a.total_cmp(b));
    vs.sort_by(|a, b| a.total_cmp(b));
    let lo = pts.len() / 20;
    let hi = (pts.len() - 1).saturating_sub(lo);
    let w = (us[hi] - us[lo]).max(min_w);
    let h = (vs[hi] - vs[lo]).max(min_h);
    let u_mid = 0.5 * (us[lo] + us[hi]);
    let v_mid = 0.5 * (vs[lo] + vs[hi]);
    let cx = mx + u_mid * c - v_mid * s;
    let cy = my + u_mid * s + v_mid * c;
    let rot = (theta.to_degrees().round() as i32).rem_euclid(360);
    Some((cx, cy, w, h, rot))
}

fn avg_rgb_of_pts(draft: &CelDraft, pts: &[(f32, f32)]) -> [u8; 3] {
    if pts.is_empty() {
        return [238, 247, 242];
    }
    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    for &(x, y) in pts {
        let p = draft.canvas_rgba.get_pixel(x as u32, y as u32).0;
        sr += p[0] as u64;
        sg += p[1] as u64;
        sb += p[2] as u64;
    }
    let n = pts.len() as u64;
    [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8]
}

/// 为检测到的单只眼睛生成分层矢量贴纸（眼白→虹膜底→虹膜亮部→瞳孔→上睫毛→白高光→眉毛）。
fn build_single_eye(
    draft: &CelDraft,
    eye_box: [u32; 4],
    eye_idx: usize,
    skin_lum: f32,
    eye_tilt: f32,
    out: &mut Vec<ArtisanSticker>,
) {
    let [x0, y0, x1, y1] = eye_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 14 || bh < 12 {
        return;
    }

    let mut sclera_pts = Vec::new();
    let mut iris_pts = Vec::new();
    let mut bright_iris_pts = Vec::new();
    let mut pupil_pts = Vec::new();
    let mut lash_pts = Vec::new();
    let mut highlight_pts = Vec::new();

    // 先找虹膜核心（彩色或深色主体）
    for y in y0..y1 {
        for x in x0..x1 {
            if draft.fg_mask[(y * CANVAS_W + x) as usize] < 128 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let sat = r.max(g).max(b) - r.min(g).min(b);
            let rel_y = (y - y0) as f32 / bh.max(1) as f32;

            if lum < 75.0 {
                if rel_y < 0.45 {
                    lash_pts.push((x as f32, y as f32));
                } else {
                    pupil_pts.push((x as f32, y as f32));
                }
            } else if sat >= 38.0 && lum < 215.0 {
                iris_pts.push((x as f32, y as f32));
                if lum >= 115.0 {
                    bright_iris_pts.push((x as f32, y as f32));
                }
            } else if lum >= 225.0 && sat <= 24.0 && rel_y >= 0.22 && rel_y <= 0.85 {
                sclera_pts.push((x as f32, y as f32));
                if lum >= 244.0 {
                    highlight_pts.push((x as f32, y as f32));
                }
            } else if lum < skin_lum - 52.0 && rel_y < 0.50 {
                lash_pts.push((x as f32, y as f32));
            }
        }
    }

    let tag = if eye_idx == 0 { "左眼" } else { "右眼" };

    // 1. 眼白底（象牙白 364341，干净椭圆）
    let mut eye_all: Vec<(f32, f32)> = Vec::new();
    eye_all.extend_from_slice(&sclera_pts);
    eye_all.extend_from_slice(&iris_pts);
    eye_all.extend_from_slice(&pupil_pts);

    if let Some((cx, cy, w, h, rot)) = fit_oriented_ellipse(&eye_all, 14.0, 10.0) {
        let s = Sticker::new_centered(
            SHAPE_ELLIPSE,
            364341,
            cx,
            cy,
            w.min(bw as f64 * 0.92),
            h.min(bh as f64 * 0.78),
            rot,
            100,
        );
        out.push(ArtisanSticker {
            sticker: s,
            meta: make_meta(format!("{tag}·眼白"), SemanticGroup::Eyes, ColorSlot::Highlight, "sclera"),
        });
    }

    // 2. 虹膜底色（精准匹配色板主瞳色）
    let mut iris_core: Vec<(f32, f32)> = iris_pts.clone();
    iris_core.extend_from_slice(&pupil_pts);
    if let Some((cx, cy, w, h, rot)) = fit_oriented_ellipse(&iris_core, 10.0, 10.0) {
        let iris_rgb = if !iris_pts.is_empty() {
            avg_rgb_of_pts(draft, &iris_pts)
        } else {
            avg_rgb_of_pts(draft, &iris_core)
        };
        let iris_pid = PALETTE_IDS[find_nearest_palette_idx(iris_rgb)];
        let s = Sticker::new_centered(
            SHAPE_ELLIPSE,
            iris_pid,
            cx,
            cy,
            w.min(bw as f64 * 0.68),
            h.min(bh as f64 * 0.68),
            rot,
            100,
        );
        out.push(ArtisanSticker {
            sticker: s,
            meta: make_meta(format!("{tag}·虹膜"), SemanticGroup::Eyes, ColorSlot::Eyes, "iris"),
        });

        // 3. 虹膜亮部半月（位于虹膜中下方）
        if bright_iris_pts.len() >= 8 {
            if let Some((bcx, bcy, bw_i, bh_i, brot)) = fit_oriented_ellipse(&bright_iris_pts, 10.0, 10.0) {
                let b_rgb = avg_rgb_of_pts(draft, &bright_iris_pts);
                let b_pid = PALETTE_IDS[find_nearest_palette_idx(b_rgb)];
                if b_pid != iris_pid {
                    let s_bright = Sticker::new_centered(
                        SHAPE_ELLIPSE,
                        b_pid,
                        bcx,
                        bcy,
                        bw_i.min(w * 0.78).max(10.0),
                        bh_i.min(h * 0.58).max(10.0),
                        brot,
                        85,
                    );
                    out.push(ArtisanSticker {
                        sticker: s_bright,
                        meta: make_meta(
                            format!("{tag}·虹膜亮部"),
                            SemanticGroup::Eyes,
                            ColorSlot::Eyes,
                            "iris_bright",
                        ),
                    });
                }
            }
        }

        // 4. 瞳孔深核
        if pupil_pts.len() >= 6 {
            if let Some((pcx, pcy, pw, ph, prot)) = fit_oriented_ellipse(&pupil_pts, 10.0, 10.0) {
                let s_pup = Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    draft.lineart_paster_id,
                    pcx,
                    pcy,
                    pw.min(w * 0.55).max(10.0),
                    ph.min(h * 0.55).max(10.0),
                    prot,
                    92,
                );
                out.push(ArtisanSticker {
                    sticker: s_pup,
                    meta: make_meta(
                        format!("{tag}·瞳孔"),
                        SemanticGroup::Eyes,
                        ColorSlot::Lineart,
                        "pupil",
                    ),
                });
            }
        }

        // 5. 上睫毛弯弧（利落平滑椭圆弧，严禁五角星/尖刺！）
        if lash_pts.len() >= 10 {
            if let Some((lcx, lcy, lw, lh, lrot)) = fit_oriented_ellipse(&lash_pts, 16.0, 10.0) {
                let s_lash = Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    draft.lineart_paster_id,
                    lcx,
                    lcy,
                    lw.min(bw as f64 * 0.98).max(14.0),
                    lh.clamp(10.0, 14.0),
                    lrot,
                    100,
                );
                out.push(ArtisanSticker {
                    sticker: s_lash,
                    meta: make_meta(
                        format!("{tag}·上睫毛"),
                        SemanticGroup::Eyes,
                        ColorSlot::Lineart,
                        "eyelash",
                    ),
                });
            }
        }

        // 6. 纯白高光点（筛出位于虹膜范围内的最亮像素群）
        let in_iris_hl: Vec<(f32, f32)> = highlight_pts
            .into_iter()
            .filter(|&(hx, hy)| (hx as f64 - cx).hypot(hy as f64 - cy) <= w.max(h) * 0.48)
            .collect();
        if in_iris_hl.len() >= 3 {
            let hx = in_iris_hl.iter().map(|p| p.0 as f64).sum::<f64>() / in_iris_hl.len() as f64;
            let hy = in_iris_hl.iter().map(|p| p.1 as f64).sum::<f64>() / in_iris_hl.len() as f64;
            let s_hl = Sticker::new_centered(
                SHAPE_ELLIPSE,
                364341,
                hx,
                hy,
                10.0,
                10.0,
                eye_tilt.round() as i32,
                88,
            );
            out.push(ArtisanSticker {
                sticker: s_hl,
                meta: make_meta(
                    format!("{tag}·眸光高光"),
                    SemanticGroup::Eyes,
                    ColorSlot::Highlight,
                    "catchlight",
                ),
            });
        }
    }
}

/// 为检测到的嘴巴与鼻子生成洁净暖系矢量贴纸（自动压入共享肤色罩色层之下，绝无星形与冷白条！）。
fn build_mouth_and_nose(
    draft: &CelDraft,
    mouth_box: [u32; 4],
    nose_pt: Option<[f32; 2]>,
    skin_lum: f32,
    eye_tilt: f32,
    out: &mut Vec<ArtisanSticker>,
) {
    let [x0, y0, x1, y1] = mouth_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 12 || bh < 10 {
        return;
    }

    // 区分：A) 赛璐璐张嘴粉唇（高暖粉红饱和度区域） vs B) 折纸/线描细微笑弧线（仅限嘴框内椭圆且上下皆为脸颊肤色，绝不误吸下颌线！）
    let mut pink_mouth_pts = Vec::new();
    let mut dark_line_pts = Vec::new();
    let mcx = 0.5 * (x0 + x1) as f32;
    let mcy = 0.5 * (y0 + y1) as f32;
    let rx = (0.38 * bw as f32).max(6.0);
    let ry = (0.36 * bh as f32).max(6.0);

    for y in y0..y1 {
        let dy_n = (y as f32 - mcy) / ry;
        for x in x0..x1 {
            let dx_n = (x as f32 - mcx) / rx;
            if dx_n * dx_n + dy_n * dy_n > 1.0 {
                continue;
            }
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 || draft.smooth_zone_mask[idx] < 180 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let red_excess = r - 0.5 * (g + b);

            if red_excess >= 26.0 && lum < skin_lum - 10.0 && lum >= 95.0 {
                pink_mouth_pts.push((x as f32, y as f32));
            }
            // 仅捕捉真正的 2px 微笑线（上下 6px 均为明亮肤色，排除下颌边/刘海！）
            if (draft.thin_ridge_mask[idx] >= 36 || (lum < skin_lum - 20.0 && red_excess >= 4.0))
                && y >= 7
                && y + 7 < CANVAS_H
            {
                let p_up = draft.canvas_rgba.get_pixel(x, y - 6).0;
                let p_dn = draft.canvas_rgba.get_pixel(x, y + 6).0;
                let lum_up = 0.299 * p_up[0] as f32 + 0.587 * p_up[1] as f32 + 0.114 * p_up[2] as f32;
                let lum_dn = 0.299 * p_dn[0] as f32 + 0.587 * p_dn[1] as f32 + 0.114 * p_dn[2] as f32;
                if lum_up >= skin_lum - 26.0 && lum_dn >= skin_lum - 26.0 {
                    dark_line_pts.push((x as f32, y as f32));
                }
            }
        }
    }

    if pink_mouth_pts.len() >= 28 {
        // 赛璐璐粉嫩微笑（压入肤色罩层下方，利用纯净椭圆 + 上唇贴合皮肤基色弧，零冷白胶布！）
        if let Some((cx, cy, w, h, rot)) = fit_oriented_ellipse(&pink_mouth_pts, 14.0, 10.0) {
            let m_rgb = avg_rgb_of_pts(draft, &pink_mouth_pts);
            let m_pid = PALETTE_IDS[find_nearest_palette_idx(m_rgb)];
            let s_lip = Sticker::new_centered(
                SHAPE_ELLIPSE,
                m_pid,
                cx,
                cy,
                w.clamp(12.0, bw as f64 * 0.85),
                h.clamp(10.0, bh as f64 * 0.72),
                rot,
                100,
            );
            out.push(ArtisanSticker {
                sticker: s_lip,
                meta: make_meta("微笑粉唇", SemanticGroup::FaceLineart, ColorSlot::SkinShadow, "mouth_lip"),
            });
        }
    } else if dark_line_pts.len() >= 8 {
        // 纤细暖栗褐微笑弧线：压在共享肤色罩层下方！
        // 下层暖栗褐椭圆 + 上方偏移 2.1px 同底色象牙白椭圆（位于共享肤色罩层之下，罩层盖上后浑然一体 ΔE=0 零冷白印！）
        if let Some((cx, cy, w, _h, rot)) = fit_oriented_ellipse(&dark_line_pts, 20.0, 10.0) {
            let rad = (rot as f64).to_radians();
            // 向上法向量（确保朝向 y 负方向/额头方向）
            let mut up_x = rad.sin();
            let mut up_y = -rad.cos();
            if up_y > 0.0 {
                up_x = -up_x;
                up_y = -up_y;
            }
            let sw = w.clamp(22.0, 44.0);
            let s_stroke = Sticker::new_centered(
                SHAPE_ELLIPSE,
                364328, // 暖栗褐微线
                cx,
                cy,
                sw,
                10.0,
                rot,
                84,
            );
            let s_carve = Sticker::new_centered(
                SHAPE_ELLIPSE,
                364341, // 象牙白基色（将被上方的共享肤色罩层统一染成完美肤色！）
                cx + up_x * 2.1,
                cy + up_y * 2.1,
                sw + 3.0,
                10.0,
                rot,
                100,
            );
            let mut m_stroke = make_meta("微笑暖线", SemanticGroup::FaceLineart, ColorSlot::Lineart, "mouth_stroke");
            m_stroke.locked = true;
            let mut m_carve = make_meta(
                "微笑上沿柔裁（罩层下）",
                SemanticGroup::FaceLineart,
                ColorSlot::Skin,
                "mouth_carve",
            );
            m_carve.locked = true;
            out.push(ArtisanSticker { sticker: s_stroke, meta: m_stroke });
            out.push(ArtisanSticker { sticker: s_carve, meta: m_carve });
        }
    }

    // 精致鼻影点（暖米/粉影低透明压入肤色罩层下）
    if let Some([nx, ny]) = nose_pt {
        let ix = (nx.round() as u32).clamp(2, CANVAS_W - 3);
        let iy = (ny.round() as u32).clamp(2, CANVAS_H - 3);
        let mut ridge_hit = false;
        for dy in -5i32..=5 {
            for dx in -5i32..=5 {
                let gi = ((iy as i32 + dy) as usize) * CANVAS_W as usize + (ix as i32 + dx) as usize;
                if draft.thin_ridge_mask[gi] >= 55 {
                    ridge_hit = true;
                }
            }
        }
        if ridge_hit {
            let s_nose = Sticker::new_centered(
                SHAPE_RECT,
                354530,
                nx as f64,
                ny as f64,
                10.0,
                10.0,
                (eye_tilt.round() as i32 + 45).rem_euclid(360),
                24,
            );
            out.push(ArtisanSticker {
                sticker: s_nose,
                meta: make_meta("鼻翼柔影", SemanticGroup::FaceShadow, ColorSlot::SkinShadow, "nose_shadow"),
            });
        }
    }
}

/// 生成完整五官矢量分层包（若图中未检测到人物面部则返回空包，零误触发）。
pub fn generate_face_vectors(draft: &CelDraft) -> FaceVectorBundle {
    let mut bundle = FaceVectorBundle::default();
    let Some(face) = draft.face.as_ref() else {
        return bundle;
    };

    // 估计脸部肤色基准亮度
    let [fx0, fy0, fx1, fy1] = face.face_box;
    let mut lums = Vec::new();
    for y in (fy0..fy1).step_by(3) {
        for x in (fx0..fx1).step_by(3) {
            if draft.fg_mask[(y * CANVAS_W + x) as usize] >= 128 {
                let p = draft.canvas_rgba.get_pixel(x, y).0;
                lums.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
            }
        }
    }
    lums.sort_by(|a, b| a.total_cmp(b));
    let skin_lum = if lums.len() > 20 {
        lums[(lums.len() * 7) / 10]
    } else {
        225.0
    };

    if let Some(mb) = face.mouth_box {
        build_mouth_and_nose(draft, mb, face.nose_pt, skin_lum, face.eye_tilt_deg, &mut bundle.under_glaze);
    }

    for (i, eb) in [face.left_eye, face.right_eye].into_iter().flatten().enumerate() {
        build_single_eye(draft, eb, i, skin_lum, face.eye_tilt_deg, &mut bundle.eyes_and_brows);
    }

    bundle
}

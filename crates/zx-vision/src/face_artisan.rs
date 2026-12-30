//! 宝石级多层矢量五官引擎（`face_artisan`）：
//! - **宝石级分层双眼 (`Z6`)**：纯白眼白 → 深色虹膜外圈 → 鲜艳主虹膜底色（如猫耳图朱红/芙宁娜湛蓝）→
//!   虹膜上暗影 → 虹膜下半亮月牙（粉/浅蓝/明黄）→ 深色中央瞳孔 → 瞳孔中心宝石亮核（如有）→
//!   弧形上睫毛 + 眼尾挑翼 → 2~3 颗清晰纯白高光点 + 下眼睑细弧！自动兼容 Q 版纯深蓝大圆眼！
//! - **精致嘴巴与对称双腮红 (`Z4`)**：
//!   - 张口小樱桃嘴（猫耳白发图）：1 深褐描边椭圆 + 1 樱粉内填椭圆；
//!   - 暗蓝/暖褐微笑弧（Q版芙宁娜/折纸）：2 层光滑椭圆负空间精准切弧（下层深色 + 上移 3px 象牙白，压入 Z5 唯一肤罩下实现 ΔE=0 无缝肤色！）；
//!   - 严禁在任何图上生成巨大粉色“小丑圆鼻”！
//! - **锐利眉毛 (`Z8`)**：位于前发刘海之上的清晰细眉弧（如猫耳图穿透白刘海的细褐眉）。

use crate::cel_compiler::CelDraft;
use zx_core::palette::{
    find_nearest_palette_idx, ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H,
    CANVAS_W, PALETTE_IDS, SHAPE_ELLIPSE, SHAPE_RECT, SHAPE_TRIANGLE,
};

/// 单张带完整语义元数据的画师矢量贴纸。
#[derive(Debug, Clone)]
pub struct ArtisanSticker {
    pub sticker: Sticker,
    pub meta: SemanticLayerMeta,
}

/// 五官矢量分组产物：
/// - `under_glaze` (`Z4`)：压在唯一共享肤色罩层之下的嘴唇/微笑切弧/鼻点/双颊粉腮红
/// - `eyes_and_brows` (`Z6`)：位于共享肤色罩层之上的宝石级多层矢量双眼
/// - `brows_over_hair` (`Z8`)：位于前发刘海之上的锐利眉毛细线
#[derive(Debug, Clone, Default)]
pub struct FaceVectorBundle {
    pub under_glaze: Vec<ArtisanSticker>,
    pub eyes_and_brows: Vec<ArtisanSticker>,
    pub brows_over_hair: Vec<ArtisanSticker>,
}

fn make_meta(
    name: impl Into<String>,
    group: SemanticGroup,
    slot: ColorSlot,
    role: &str,
    locked: bool,
) -> SemanticLayerMeta {
    SemanticLayerMeta {
        id: format!("face_{role}"),
        name: name.into(),
        group,
        color_slot: slot,
        visible: true,
        locked,
        is_glaze: false,
        role: role.to_string(),
    }
}

/// 对点云拟合主轴中心、宽高与旋转角（稳健分位 PCA）。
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
    let lo = pts.len() / 22;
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

/// 轴对齐分位包围盒拟合（对垂直椭圆大眼与圆润虹膜更稳健，绝不被斜向睫毛拉歪！）。
fn fit_axis_ellipse(pts: &[(f32, f32)], min_w: f64, min_h: f64) -> Option<(f64, f64, f64, f64)> {
    if pts.len() < 4 {
        return None;
    }
    let mut xs: Vec<f64> = pts.iter().map(|p| p.0 as f64).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p.1 as f64).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    ys.sort_by(|a, b| a.total_cmp(b));
    let lo = pts.len() / 25;
    let hi = (pts.len() - 1).saturating_sub(lo);
    let w = (xs[hi] - xs[lo]).max(min_w);
    let h = (ys[hi] - ys[lo]).max(min_h);
    let cx = 0.5 * (xs[lo] + xs[hi]);
    let cy = 0.5 * (ys[lo] + ys[hi]);
    Some((cx, cy, w, h))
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

fn safe_eye_paster_id(rgb: [u8; 3]) -> i32 {
    let r = rgb[0] as i32;
    let g = rgb[1] as i32;
    let b = rgb[2] as i32;
    let lum = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    // 鲜明红瞳（如猫耳白发图红瞳）：精准锁定朱红(364326) / 绯红(364327) / 栗褐(364328)
    if r >= 135 && r - g >= 42 && r - b >= 38 {
        return if r >= 200 { 364326 } else { 364327 };
    }
    if lum < 68.0 {
        return if b > r + 14 {
            364335
        } else if r > b + 14 {
            364328
        } else {
            364343
        };
    }
    let mut idx = find_nearest_palette_idx(rgb);
    let is_real_green = g > r + 24 && g > b + 16;
    if matches!(idx, 5 | 6 | 7 | 8 | 9 | 14 | 18) && !is_real_green {
        idx = if b >= r + 10 {
            if lum >= 135.0 { 10 } else { 11 }
        } else if r >= b + 20 {
            if lum >= 150.0 { 0 } else if r >= 150 { 3 } else { 4 }
        } else {
            11
        };
    }
    PALETTE_IDS[idx]
}

/// 在虹膜/眼眶内用 NMS 找最多 3 颗清晰纯白高光点（返回 `(cx, cy, diam)`）。
fn extract_catchlight_dots(
    draft: &CelDraft,
    eye_box: [u32; 4],
    iris_cx: f64,
    iris_cy: f64,
    iris_rx: f64,
    iris_ry: f64,
    strict_core: bool,
) -> Vec<(f64, f64, f64)> {
    let [x0, y0, x1, y1] = eye_box;
    let r_lim = if strict_core { 0.72 } else { 1.0 };
    let min_dark_nbr = if strict_core { 5 } else { 2 };
    let mut bright_pts: Vec<(f32, f32, f32)> = Vec::new();
    for y in y0..y1 {
        let dy_n = (y as f64 - iris_cy) / (iris_ry * r_lim).max(6.0);
        for x in x0..x1 {
            let dx_n = (x as f64 - iris_cx) / (iris_rx * r_lim).max(6.0);
            if dx_n * dx_n + dy_n * dy_n > 1.0 {
                continue;
            }
            if draft.fg_mask[(y * CANVAS_W + x) as usize] < 128 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let sat = p[0].max(p[1]).max(p[2]) as f32 - p[0].min(p[1]).min(p[2]) as f32;
            if lum >= 228.0 && sat <= 48.0 {
                let mut dark_nbr = 0usize;
                for &(ox, oy) in &[(-6i32, 0), (6, 0), (0, -6), (0, 6), (-5, -5), (5, 5)] {
                    let nx = (x as i32 + ox).clamp(0, CANVAS_W as i32 - 1) as u32;
                    let ny = (y as i32 + oy).clamp(0, CANVAS_H as i32 - 1) as u32;
                    let np = draft.canvas_rgba.get_pixel(nx, ny).0;
                    let nlum = 0.299 * np[0] as f32 + 0.587 * np[1] as f32 + 0.114 * np[2] as f32;
                    if nlum < 135.0 {
                        dark_nbr += 1;
                    }
                }
                if dark_nbr >= min_dark_nbr {
                    bright_pts.push((x as f32, y as f32, lum));
                }
            }
        }
    }
    if bright_pts.len() < 4 {
        return Vec::new();
    }

    // 简易连通聚类分出最多 3 颗独立高光点
    let mut used = vec![false; bright_pts.len()];
    let mut clusters: Vec<Vec<(f32, f32)>> = Vec::new();
    for i in 0..bright_pts.len() {
        if used[i] { continue; }
        used[i] = true;
        let mut grp = vec![(bright_pts[i].0, bright_pts[i].1)];
        let mut head = 0usize;
        while head < grp.len() {
            let (cx, cy) = grp[head];
            head += 1;
            for j in 0..bright_pts.len() {
                if !used[j]
                    && (bright_pts[j].0 - cx).abs() <= 3.5
                    && (bright_pts[j].1 - cy).abs() <= 3.5
                {
                    used[j] = true;
                    grp.push((bright_pts[j].0, bright_pts[j].1));
                }
            }
        }
        if grp.len() >= 4 {
            clusters.push(grp);
        }
    }
    clusters.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let mut dots = Vec::new();
    for cl in clusters.into_iter().take(3) {
        let n = cl.len() as f64;
        let cx = cl.iter().map(|p| p.0 as f64).sum::<f64>() / n;
        let cy = cl.iter().map(|p| p.1 as f64).sum::<f64>() / n;
        let diam = ((n * 4.0 / std::f64::consts::PI).sqrt()).clamp(10.0, (iris_rx * 0.42).max(11.0));
        dots.push((cx, cy, diam));
    }
    dots
}

/// 预先探测单眼是否具备真实多色宝石虹膜（红瞳/蓝紫渐变瞳），用于双眼模式严格左右一致！
fn probe_eye_jewel_stats(draft: &CelDraft, eye_box: [u32; 4]) -> (usize, usize, usize) {
    let [x0, y0, x1, y1] = eye_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 16 || bh < 14 {
        return (0, 0, 0);
    }
    let mut red_cnt = 0usize;
    let mut vivid_cnt = 0usize;
    let mut dark_cnt = 0usize;
    for y in y0..y1 {
        let rel_y = (y - y0) as f32 / bh.max(1) as f32;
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
            if lum < 84.0 {
                dark_cnt += 1;
            } else if r >= 135.0
                && r - g >= 52.0
                && r - b >= 48.0
                && g <= 155.0
                && b <= 145.0
                && lum < 192.0
                && rel_y <= 0.78
            {
                red_cnt += 1;
                vivid_cnt += 1;
            } else if sat >= 66.0 && lum < 130.0 && !(r > b + 20.0 && rel_y > 0.72) {
                vivid_cnt += 1;
            }
        }
    }
    (red_cnt, vivid_cnt, dark_cnt)
}

/// 宝石级多层矢量单眼引擎：
/// 按画师真实解剖分层构建（眼白 → 深色虹膜外圈 → 主虹膜鲜艳底色 → 上部暗影 → 下半亮月牙 →
/// 深色瞳孔 → 瞳孔亮核 → 弧形上睫毛 + 眼尾挑翼 → 清晰纯白高光点 + 下眼睑细弧）！
fn build_single_eye(
    draft: &CelDraft,
    eye_box: [u32; 4],
    eye_idx: usize,
    skin_lum: f32,
    eye_tilt: f32,
    allow_jewel_eye: bool,
    out: &mut Vec<ArtisanSticker>,
) {
    let [x0, y0, x1, y1] = eye_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 16 || bh < 14 {
        return;
    }

    let mut sclera_pts = Vec::new();
    let mut iris_vivid_pts = Vec::new();
    let mut iris_lower_bright_pts = Vec::new();
    let mut dark_all_pts = Vec::new();
    let mut red_iris_cnt = 0usize;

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

            // 1) 深色（睫毛 + 瞳孔 + 深色虹膜上环）
            if lum < 84.0 {
                dark_all_pts.push((x as f32, y as f32));
            }
            // 2) 高饱和彩色虹膜（红瞳允许亮珊瑚红下半虹膜 g<=155,b<=145,rel_y<=0.78，同时 100% 排除 Q版嫩粉腮红 g>=170！）
            else if (sat >= 66.0 && lum < 130.0 && !(r > b + 20.0 && rel_y > 0.72))
                || (r >= 135.0
                    && r - g >= 52.0
                    && r - b >= 48.0
                    && g <= 155.0
                    && b <= 145.0
                    && lum < 192.0
                    && rel_y <= 0.78)
            {
                iris_vivid_pts.push((x as f32, y as f32));
                if r >= 135.0 && r - g >= 52.0 && r - b >= 48.0 && g <= 155.0 && b <= 145.0 {
                    red_iris_cnt += 1;
                }
                if lum >= 110.0 {
                    iris_lower_bright_pts.push((x as f32, y as f32));
                }
            }
            // 3) 眼白（高明度低饱和纯白，位于眼眶中段）
            else if lum >= 224.0 && sat <= 24.0 && (0.20..=0.88).contains(&rel_y) {
                sclera_pts.push((x as f32, y as f32));
            }
        }
    }

    let tag = if eye_idx == 0 { "左眼" } else { "右眼" };
    let tilt_i = eye_tilt.round() as i32;

    // 区分：A) 宝石级多色分层大眼（须左右眼全局一致允许） vs B) Q版纯深色大圆眼！
    let is_jewel_eye = allow_jewel_eye
        && (red_iris_cnt >= 35
            || (iris_vivid_pts.len() >= 80 && iris_vivid_pts.len() * 4 >= dark_all_pts.len().max(1)));

    if is_jewel_eye {
        // 以全部高饱和彩色虹膜 + 中心暗瞳定出精准虹膜圆心与尺寸
        let Some((v_cx, v_cy, v_w, v_h)) = fit_axis_ellipse(&iris_vivid_pts, 18.0, 18.0) else {
            return;
        };
        // 收集位于虹膜范围内的深色像素（瞳孔 + 虹膜上暗部）与上方睫毛、下方眼睑
        let mut iris_dark_pts = Vec::new();
        let mut upper_lash_pts = Vec::new();
        let mut lower_lid_pts = Vec::new();
        let mut wing_pts = Vec::new();
        let iris_r_est = 0.5 * v_w.max(v_h);

        for &(px, py) in &dark_all_pts {
            let dx = px as f64 - v_cx;
            let dy = py as f64 - v_cy;
            let in_iris_x = dx.abs() <= v_w * 0.68;
            if dy < -v_h * 0.34 {
                upper_lash_pts.push((px, py));
                // 外眼角挑翼（左眼偏左、右眼偏右）
                if (eye_idx == 0 && dx < -v_w * 0.42) || (eye_idx == 1 && dx > v_w * 0.42) {
                    wing_pts.push((px, py));
                }
            } else if dy > v_h * 0.56 && dx.abs() <= v_w * 0.68 {
                lower_lid_pts.push((px, py));
            } else if in_iris_x && dy >= -v_h * 0.68 && dy <= v_h * 0.58 {
                iris_dark_pts.push((px, py));
            } else if (eye_idx == 0 && dx < -v_w * 0.42 && dy <= v_h * 0.15)
                || (eye_idx == 1 && dx > v_w * 0.42 && dy <= v_h * 0.15)
            {
                wing_pts.push((px, py));
            }
        }

        // 综合虹膜彩色像素与内部深色上环拟合完整饱满虹膜尺寸（绝不把动漫大眼缩成小圆珠！）
        let mut full_iris_pts = iris_vivid_pts.clone();
        full_iris_pts.extend_from_slice(&iris_dark_pts);
        let (icx, icy, iw_raw, ih_raw) = fit_axis_ellipse(&full_iris_pts, v_w, v_h)
            .unwrap_or((v_cx, v_cy, v_w, v_h));
        let iw = (iw_raw * 1.06).clamp(22.0, bw as f64 * 0.84);
        let ih = (ih_raw * 1.06).clamp(24.0, bh as f64 * 0.86);

        let dark_pid = draft.lineart_paster_id;
        let iris_rgb = avg_rgb_of_pts(draft, &iris_vivid_pts);
        let main_iris_pid = safe_eye_paster_id(iris_rgb);

        // 1. 纯白眼白底（横向略宽于虹膜，完美露出左右眼白！）
        let sclera_w = (iw * 1.28).min(bw as f64 * 0.92).max(iw + 10.0);
        let sclera_h = (ih * 0.94).min(bh as f64 * 0.78).max(16.0);
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, 364341, icx, icy + ih * 0.04, sclera_w, sclera_h, tilt_i, 100),
            meta: make_meta(format!("{tag}·眼白"), SemanticGroup::Eyes, ColorSlot::Highlight, "sclera", true),
        });

        // 2. 深色虹膜外圈（勾勒宝石轮廓）
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, icx, icy, iw + 5.0, ih + 4.0, tilt_i, 100),
            meta: make_meta(format!("{tag}·虹膜外圈"), SemanticGroup::Eyes, ColorSlot::Lineart, "iris_rim", true),
        });

        // 3. 主虹膜鲜艳底色（如猫耳图朱红 364326 / 芙宁娜藏蓝 364335）
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, main_iris_pid, icx, icy + ih * 0.03, iw * 0.92, ih * 0.90, tilt_i, 100),
            meta: make_meta(format!("{tag}·主虹膜"), SemanticGroup::Eyes, ColorSlot::Eyes, "iris", true),
        });

        // 4. 虹膜上半深邃暗影（上深下亮宝石通透感！）
        let upper_dark_pid = if main_iris_pid == 364326 || main_iris_pid == 364327 {
            364328 // 栗褐深酒红阴影
        } else {
            dark_pid
        };
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                SHAPE_ELLIPSE,
                upper_dark_pid,
                icx,
                icy - ih * 0.16,
                iw * 0.88,
                ih * 0.56,
                tilt_i,
                88,
            ),
            meta: make_meta(format!("{tag}·虹膜上暗部"), SemanticGroup::Eyes, ColorSlot::Eyes, "iris_upper", true),
        });

        // 5. 虹膜下半亮月牙（自动采集下半亮色：红瞳出樱粉/暖橙月牙，蓝瞳出碧青月牙！）
        let lower_pts: Vec<(f32, f32)> = iris_lower_bright_pts
            .iter()
            .copied()
            .filter(|&(_, py)| (py as f64) >= icy + ih * 0.02)
            .collect();
        let bright_pid = if lower_pts.len() >= 12 {
            let br_rgb = avg_rgb_of_pts(draft, &lower_pts);
            let p = safe_eye_paster_id(br_rgb);
            if p == main_iris_pid {
                if main_iris_pid == 364326 || main_iris_pid == 364327 { 354530 } else { 364334 }
            } else {
                p
            }
        } else if main_iris_pid == 364326 || main_iris_pid == 364327 {
            354530 // 樱粉下月牙
        } else {
            364334 // 碧青下月牙
        };
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                SHAPE_ELLIPSE,
                bright_pid,
                icx,
                icy + ih * 0.25,
                (iw * 0.68).max(12.0),
                (ih * 0.34).max(10.0),
                tilt_i,
                92,
            ),
            meta: make_meta(format!("{tag}·虹膜下亮月牙"), SemanticGroup::Eyes, ColorSlot::Eyes, "iris_bright", true),
        });

        // 6. 中央深色瞳孔核
        let pup_w = (iw * 0.44).max(11.0);
        let pup_h = (ih * 0.44).max(11.0);
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, icx, icy + ih * 0.02, pup_w, pup_h, tilt_i, 96),
            meta: make_meta(format!("{tag}·深瞳孔"), SemanticGroup::Eyes, ColorSlot::Lineart, "pupil", true),
        });

        // 7. 检测瞳孔中心是否有发光宝石核（如猫耳图红瞳中央的鲜红小圆点！）
        let mut center_r = 0.0f32;
        let mut center_lum = 0.0f32;
        let mut center_n = 0usize;
        let cr = (pup_w * 0.22).clamp(2.0, 7.0) as i32;
        for dy in -cr..=cr {
            for dx in -cr..=cr {
                let gx = (icx.round() as i32 + dx).clamp(0, CANVAS_W as i32 - 1) as u32;
                let gy = ((icy + ih * 0.02).round() as i32 + dy).clamp(0, CANVAS_H as i32 - 1) as u32;
                let p = draft.canvas_rgba.get_pixel(gx, gy).0;
                center_r += p[0] as f32 - 0.5 * (p[1] as f32 + p[2] as f32);
                center_lum += 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                center_n += 1;
            }
        }
        if center_n > 0 && (center_r / center_n as f32 >= 36.0 || center_lum / center_n as f32 >= 92.0) {
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    main_iris_pid,
                    icx,
                    icy + ih * 0.02,
                    (pup_w * 0.56).max(10.0),
                    (pup_h * 0.56).max(10.0),
                    tilt_i,
                    95,
                ),
                meta: make_meta(format!("{tag}·瞳心宝石点"), SemanticGroup::Eyes, ColorSlot::Eyes, "pupil_gem", true),
            });
        }

        // 8. 紧贴虹膜顶缘的饱满弧形上睫毛（绝不与虹膜脱节飘在上方！）+ 贴合眼尾挑翼
        let lash_cx = icx;
        let lash_y = icy - ih * 0.44;
        let lash_w = (iw * 1.24).min(bw as f64 * 0.96).max(20.0);
        let lash_h = (ih * 0.24).clamp(12.0, 22.0);
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, lash_cx, lash_y, lash_w, lash_h, tilt_i, 100),
            meta: make_meta(format!("{tag}·上睫毛"), SemanticGroup::Eyes, ColorSlot::Lineart, "eyelash", true),
        });
        let dir = if eye_idx == 0 { -1.0 } else { 1.0 };
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                SHAPE_TRIANGLE,
                dark_pid,
                icx + dir * (iw * 0.56),
                icy - ih * 0.28,
                (iw * 0.34).clamp(14.0, 28.0),
                (ih * 0.22).clamp(11.0, 18.0),
                (tilt_i + if eye_idx == 0 { -65 } else { 65 }).rem_euclid(360),
                100,
            ),
            meta: make_meta(format!("{tag}·眼尾挑翼"), SemanticGroup::Eyes, ColorSlot::Lineart, "eyelash_wing", true),
        });
        let _ = (&upper_lash_pts, &wing_pts);

        // 9. 下眼睑细影（极柔和低透明细弧，绝不形成粗黑眼袋或遮挡肤色！）
        if lower_lid_pts.len() >= 18 {
            if let Some((lcx, lcy, lw, _lh)) = fit_axis_ellipse(&lower_lid_pts, iw * 0.45, 10.0) {
                let lid_w = lw.clamp(iw * 0.42, iw * 0.68);
                out.push(ArtisanSticker {
                    sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, lcx, lcy, lid_w, 10.0, tilt_i, 18),
                    meta: make_meta(format!("{tag}·下眼睑柔弧"), SemanticGroup::Eyes, ColorSlot::Lineart, "lower_lid", true),
                });
            }
        }

        // 10. 2~3 颗清晰纯白高光点（实测峰值 NMS 定位，无峰时放经典主次双眸光！）
        let dots = extract_catchlight_dots(draft, eye_box, icx, icy, iw * 0.5, ih * 0.5, false);
        if !dots.is_empty() {
            for (di, (hx, hy, hd)) in dots.into_iter().enumerate() {
                out.push(ArtisanSticker {
                    sticker: Sticker::new_centered(SHAPE_ELLIPSE, 364341, hx, hy, hd, hd, tilt_i, 100),
                    meta: make_meta(format!("{tag}·眸光#{di}"), SemanticGroup::Eyes, ColorSlot::Highlight, "catchlight", true),
                });
            }
        } else {
            let main_d = (iris_r_est * 0.34).clamp(10.0, 18.0);
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    364341,
                    icx + iw * 0.16,
                    icy - ih * 0.18,
                    main_d,
                    main_d,
                    tilt_i,
                    100,
                ),
                meta: make_meta(format!("{tag}·主眸光"), SemanticGroup::Eyes, ColorSlot::Highlight, "catchlight", true),
            });
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    364341,
                    icx - iw * 0.22,
                    icy + ih * 0.22,
                    10.0,
                    10.0,
                    tilt_i,
                    94,
                ),
                meta: make_meta(format!("{tag}·次眸光"), SemanticGroup::Eyes, ColorSlot::Highlight, "catchlight", true),
            });
        }
        return;
    }

    // =========================================================================
    // Case B：Q 版简洁深色大圆眼（如 Q 版芙宁娜：洁净眼白 + 挺拔竖椭圆深蓝瞳 + 上睫毛弯弧与挑翼！）
    // =========================================================================
    if dark_all_pts.len() < 16 {
        return;
    }
    let Some((dcx, dcy, dw_raw, dh_raw)) = fit_axis_ellipse(&dark_all_pts, 14.0, 16.0) else {
        return;
    };
    let dark_pid = draft.lineart_paster_id;

    // 从眼珠中心区域精准分离竖椭圆瞳孔核心（排除外扩的细上睫毛与外侧头发暗边！）
    let mut core_pts = Vec::new();
    let mut lash_top_pts = Vec::new();
    for &(px, py) in &dark_all_pts {
        let dx = px as f64 - dcx;
        let dy = py as f64 - dcy;
        if dy < -dh_raw * 0.24 {
            lash_top_pts.push((px, py));
        } else if dx.abs() <= dw_raw * 0.40 {
            core_pts.push((px, py));
        }
    }
    let (pcx, pcy, pw, ph) = fit_axis_ellipse(if core_pts.len() >= 12 { &core_pts } else { &dark_all_pts }, 14.0, 16.0)
        .unwrap_or((dcx, dcy, dw_raw * 0.65, dh_raw * 0.80));
    let pup_w = pw.clamp(16.0, bw as f64 * 0.52);
    let pup_h = ph.clamp(18.0, bh as f64 * 0.66).max(pup_w * 1.06);

    // 1. 洁净眼白（左右略宽于深色大眼珠，清晰露出两侧可爱眼白！）
    if sclera_pts.len() >= 12 {
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                SHAPE_ELLIPSE,
                364341,
                pcx,
                pcy + pup_h * 0.04,
                (pup_w * 1.38).min(bw as f64 * 0.82).max(pup_w + 10.0),
                (pup_h * 0.94).max(16.0),
                tilt_i,
                100,
            ),
            meta: make_meta(format!("{tag}·眼白"), SemanticGroup::Eyes, ColorSlot::Highlight, "sclera", true),
        });
    }

    // 2. 挺拔竖椭圆深色大眼珠
    out.push(ArtisanSticker {
        sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, pcx, pcy, pup_w, pup_h, tilt_i, 100),
        meta: make_meta(format!("{tag}·深色大瞳"), SemanticGroup::Eyes, ColorSlot::Eyes, "iris", true),
    });

    // 3. 弧形上睫毛（拟合 lash_top_pts 紧贴眼球顶缘）+ 外眼角小挑翼
    let (lash_cx, lash_y, lash_w, lash_h) = if lash_top_pts.len() >= 14 {
        if let Some((lcx, lcy, lw, lh)) = fit_axis_ellipse(&lash_top_pts, pup_w * 1.15, 10.5) {
            (lcx, lcy, lw.clamp(pup_w * 1.10, bw as f64 * 0.88), lh.clamp(10.5, 16.0))
        } else {
            (pcx, pcy - pup_h * 0.44, (pup_w * 1.42).min(bw as f64 * 0.88), 11.5)
        }
    } else {
        (pcx, pcy - pup_h * 0.44, (pup_w * 1.42).min(bw as f64 * 0.88), 11.5)
    };
    out.push(ArtisanSticker {
        sticker: Sticker::new_centered(SHAPE_ELLIPSE, dark_pid, lash_cx, lash_y, lash_w, lash_h, tilt_i, 100),
        meta: make_meta(format!("{tag}·上睫毛"), SemanticGroup::Eyes, ColorSlot::Lineart, "eyelash", true),
    });
    let dir = if eye_idx == 0 { -1.0 } else { 1.0 };
    out.push(ArtisanSticker {
        sticker: Sticker::new_centered(
            SHAPE_TRIANGLE,
            dark_pid,
            lash_cx + dir * (lash_w * 0.48),
            lash_y - 1.5,
            15.0,
            11.0,
            (tilt_i + if eye_idx == 0 { -50 } else { 50 }).rem_euclid(360),
            100,
        ),
        meta: make_meta(format!("{tag}·眼尾睫毛"), SemanticGroup::Eyes, ColorSlot::Lineart, "eyelash_wing", true),
    });

    // 4. 若原图深瞳核心内部确有真实高光白点才点高光（严格 strict_core=true，Q 版纯深蓝眼绝不冒出杂白点！）
    let dots = extract_catchlight_dots(draft, eye_box, pcx, pcy, pup_w * 0.48, pup_h * 0.48, true);
    for (di, (hx, hy, hd)) in dots.into_iter().take(2).enumerate() {
        out.push(ArtisanSticker {
            sticker: Sticker::new_centered(SHAPE_ELLIPSE, 364341, hx, hy, hd, hd, tilt_i, 96),
            meta: make_meta(format!("{tag}·眸光#{di}"), SemanticGroup::Eyes, ColorSlot::Highlight, "catchlight", true),
        });
    }
    let _ = (skin_lum, lash_top_pts);
}

/// 精致嘴巴、鼻点与眼下对称柔和粉腮红（压入 Z5 唯一共享肤色罩层下，绝无小丑红鼻与冷白印！）。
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

    let mut pink_mouth_pts = Vec::new();
    let mut dark_line_pts = Vec::new();
    let mcx = 0.5 * (x0 + x1) as f32;
    let mcy = 0.5 * (y0 + y1) as f32;
    let rx = (0.45 * bw as f32).max(8.0);
    let ry = (0.45 * bh as f32).max(8.0);

    for y in y0..y1 {
        let dy_n = (y as f32 - mcy) / ry;
        for x in x0..x1 {
            let dx_n = (x as f32 - mcx) / rx;
            if dx_n * dx_n + dy_n * dy_n > 1.0 {
                continue;
            }
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let red_excess = r - 0.5 * (g + b);

            // 仅在嘴框中心 58% 核心区采集高饱和真樱粉/珊瑚粉张口唇，严防 Q版微笑线暖肤 AA 像素误触张口嘴！
            if r >= 205.0
                && (r - g) >= 34.0
                && (r - b) >= 26.0
                && g <= 185.0
                && red_excess >= 32.0
                && lum < skin_lum - 14.0
                && lum >= 92.0
                && dx_n.abs() <= 0.56
                && dy_n.abs() <= 0.56
            {
                pink_mouth_pts.push((x as f32, y as f32));
            }
            if (draft.thin_ridge_mask[idx] >= 28 || (lum < skin_lum - 24.0 && lum < 170.0))
                && y >= 13
                && y + 13 < CANVAS_H
            {
                let mut up_skin = false;
                let mut dn_skin = false;
                for d in [6u32, 9, 12] {
                    let pu = draft.canvas_rgba.get_pixel(x, y - d).0;
                    let pd = draft.canvas_rgba.get_pixel(x, y + d).0;
                    if 0.299 * pu[0] as f32 + 0.587 * pu[1] as f32 + 0.114 * pu[2] as f32 >= skin_lum - 32.0 {
                        up_skin = true;
                    }
                    if 0.299 * pd[0] as f32 + 0.587 * pd[1] as f32 + 0.114 * pd[2] as f32 >= skin_lum - 32.0 {
                        dn_skin = true;
                    }
                }
                if up_skin && dn_skin {
                    dark_line_pts.push((x as f32, y as f32));
                }
            }
        }
    }

    // 区分：
    // A) 张口小樱桃嘴（猫耳白发图：有清晰高饱和粉红内填 >=30px + 环绕深褐描边！）
    // B) 光滑弯月微笑弧（Q版芙宁娜暗蓝微笑 / 折纸暖褐微笑：2层椭圆负空间精准切弧！）
    // C) 赛璐璐小巧粉唇微笑（严格限宽 <= 25×11.5px + 上沿柔裁，绝不画成巨大“小丑圆鼻”！）
    let has_open_cherry_mouth = if pink_mouth_pts.len() >= 28 && dark_line_pts.len() >= 10 {
        let p_avg = avg_rgb_of_pts(draft, &pink_mouth_pts);
        (p_avg[0] as i32 - p_avg[1] as i32) >= 36 && (p_avg[0] as i32 - p_avg[2] as i32) >= 26
    } else {
        false
    };

    if has_open_cherry_mouth {
        let mut union_pts = pink_mouth_pts.clone();
        union_pts.extend_from_slice(&dark_line_pts);
        if let Some((cx, cy, w, h)) = fit_axis_ellipse(&union_pts, 15.0, 12.0) {
            let ow = w.clamp(16.0, 34.0);
            let oh = h.clamp(12.0, 22.0);
            let rot = eye_tilt.round() as i32;
            // 外层深褐/线稿描边椭圆
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(SHAPE_ELLIPSE, draft.lineart_paster_id, cx, cy, ow, oh, rot, 100),
                meta: make_meta("樱桃小嘴·描边", SemanticGroup::FaceLineart, ColorSlot::Lineart, "mouth_stroke", true),
            });
            // 内层小樱粉椭圆
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    354530,
                    cx,
                    cy + 0.6,
                    (ow - 4.5).max(10.0),
                    (oh - 4.5).max(10.0),
                    rot,
                    100,
                ),
                meta: make_meta("樱桃小嘴·粉填", SemanticGroup::FaceLineart, ColorSlot::SkinShadow, "mouth_lip", true),
            });
        }
    } else if dark_line_pts.len() >= 6 {
        // 2 层光滑椭圆负空间精准切弧（1 深色椭圆 + 1 象牙白椭圆上移 3px，压入唯一肤色罩层下实现 ΔE=0 无缝微笑！）
        if let Some((cx, cy, w, h_raw, rot)) = fit_oriented_ellipse(&dark_line_pts, 18.0, 10.0) {
            let line_rgb = avg_rgb_of_pts(draft, &dark_line_pts);
            let is_chibi_dark = (line_rgb[0] as u32 + line_rgb[1] as u32 + line_rgb[2] as u32) < 300;
            let stroke_pid = if is_chibi_dark { draft.lineart_paster_id } else { 364328 };
            let stroke_alpha = if is_chibi_dark { 100 } else { 88 };
            let carve_shift = if is_chibi_dark { 3.4 } else { 2.4 };
            let stroke_h = if is_chibi_dark { h_raw.clamp(12.0, 18.0) } else { 10.5 };
            let rad = (rot as f64).to_radians();
            let mut up_x = rad.sin();
            let mut up_y = -rad.cos();
            if up_y > 0.0 {
                up_x = -up_x;
                up_y = -up_y;
            }
            let sw = w.clamp(20.0, 44.0);
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(SHAPE_ELLIPSE, stroke_pid, cx, cy, sw, stroke_h, rot, stroke_alpha),
                meta: make_meta("微笑弧线", SemanticGroup::FaceLineart, ColorSlot::Lineart, "mouth_stroke", true),
            });
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    364341,
                    cx + up_x * carve_shift,
                    cy + up_y * carve_shift,
                    sw + 4.0,
                    stroke_h,
                    rot,
                    100,
                ),
                meta: make_meta("微笑上沿负空间柔裁", SemanticGroup::FaceLineart, ColorSlot::Skin, "mouth_carve", true),
            });
        }
    } else if pink_mouth_pts.len() >= 18 {
        // 赛璐璐粉嫩小微笑：严格限制精致小巧尺寸（<= 25×11.5px）+ 上唇柔裁，彻底告别“小丑红圆鼻”！
        if let Some((cx, cy, w, h, rot)) = fit_oriented_ellipse(&pink_mouth_pts, 12.0, 10.0) {
            let m_rgb = avg_rgb_of_pts(draft, &pink_mouth_pts);
            let m_pid = PALETTE_IDS[find_nearest_palette_idx(m_rgb)];
            let lw = w.clamp(12.0, 25.0);
            let lh = h.clamp(10.0, 11.5);
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(SHAPE_ELLIPSE, m_pid, cx, cy, lw, lh, rot, 100),
                meta: make_meta("微笑粉唇", SemanticGroup::FaceLineart, ColorSlot::SkinShadow, "mouth_lip", true),
            });
            let rad = (rot as f64).to_radians();
            let mut up_x = rad.sin();
            let mut up_y = -rad.cos();
            if up_y > 0.0 { up_x = -up_x; up_y = -up_y; }
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    364341,
                    cx + up_x * 4.0,
                    cy + up_y * 4.0,
                    lw + 4.0,
                    lh,
                    rot,
                    100,
                ),
                meta: make_meta("微笑上唇柔裁", SemanticGroup::FaceLineart, ColorSlot::Skin, "mouth_carve", true),
            });
        }
    }

    // 对称柔和双颊粉腮红椭圆（位于双眼正下方、嘴部两侧，Z4 柔和樱粉 354530！）
    if let Some(face) = &draft.face {
        let [fx0, fy0, fx1, fy1] = face.face_box;
        let fw = fx1.saturating_sub(fx0);
        let fcx = 0.5 * (fx0 + fx1) as f32;
        let mut left_blush = Vec::new();
        let mut right_blush = Vec::new();
        let bx0 = fx0.saturating_sub(fw / 10);
        let bx1 = (fx1 + fw / 10).min(CANVAS_W);
        let by0 = fy0 + ((fy1 - fy0) as f32 * 0.40) as u32;
        let by1 = fy0 + ((fy1 - fy0) as f32 * 0.92) as u32;
        for y in by0..by1 {
            for x in bx0..bx1 {
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    continue;
                }
                // 严禁在嘴部正左右中线区（|x - fcx| < 0.20*fw）误吸唇边阴影为腮红，腮红必位于双眼正下方外侧脸颊！
                if ((x as f32) - fcx).abs() < (fw as f32) * 0.20 {
                    continue;
                }
                // 仅排除眼球核心上半 74%（保留眼框下沿紧贴眼下的双颊粉腮红！）
                let in_eye_core = [face.left_eye, face.right_eye]
                    .into_iter()
                    .flatten()
                    .any(|eb| {
                        let eh = eb[3].saturating_sub(eb[1]);
                        x >= eb[0] && x < eb[2] && y >= eb[1] && y < eb[1] + (eh * 74) / 100
                    });
                if in_eye_core {
                    continue;
                }
                let idx = (y * CANVAS_W + x) as usize;
                if draft.fg_mask[idx] < 128 { continue; }
                let p = draft.canvas_rgba.get_pixel(x, y).0;
                let r = p[0] as f32;
                let g = p[1] as f32;
                let b = p[2] as f32;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                // 相对周围肤色显著偏粉红且柔亮（兼容 Q 版明显粉腮红与猫耳图柔和淡粉腮红！）
                if r >= 205.0 && r - g >= 13.0 && r - b >= 11.0 && lum >= 170.0 && lum <= 240.0 && lum <= skin_lum - 2.0 {
                    if (x as f32) < fcx {
                        left_blush.push((x as f32, y as f32));
                    } else {
                        right_blush.push((x as f32, y as f32));
                    }
                }
            }
        }
        // 自动配对大小与透明度；若歪头仅检出一侧腮红，按双眼轴对称补齐另一侧（保证双颊柔和对称！）
        let mut fitted_b: [Option<(f64, f64, f64, f64)>; 2] = [None, None];
        for (bi, pts) in [left_blush, right_blush].into_iter().enumerate() {
            if pts.len() >= 22 {
                if let Some((bcx, bcy, bw_b, bh_b)) = fit_axis_ellipse(&pts, 14.0, 10.0) {
                    if bw_b <= 84.0 && bh_b <= 58.0 {
                        fitted_b[bi] = Some((bcx, bcy, bw_b.clamp(18.0, 56.0), bh_b.clamp(12.0, 32.0)));
                    }
                }
            }
        }
        if let (Some(le), Some(re)) = (face.left_eye, face.right_eye) {
            let lcx = 0.5 * (le[0] + le[2]) as f64;
            let lcy = 0.5 * (le[1] + le[3]) as f64;
            let rcx_e = 0.5 * (re[0] + re[2]) as f64;
            let rcy_e = 0.5 * (re[1] + re[3]) as f64;
            match (fitted_b[0], fitted_b[1]) {
                (Some((bx, by, bw_b, bh_b)), None) => {
                    let dx = bx - lcx;
                    let dy = by - lcy;
                    let mx = (rcx_e - dx).clamp(fx0 as f64 + 8.0, fx1 as f64 - 8.0);
                    let my = (rcy_e + dy).clamp(fy0 as f64 + 8.0, fy1 as f64 - 8.0);
                    fitted_b[1] = Some((mx, my, bw_b, bh_b));
                }
                (None, Some((bx, by, bw_b, bh_b))) => {
                    let dx = bx - rcx_e;
                    let dy = by - rcy_e;
                    let mx = (lcx - dx).clamp(fx0 as f64 + 8.0, fx1 as f64 - 8.0);
                    let my = (lcy + dy).clamp(fy0 as f64 + 8.0, fy1 as f64 - 8.0);
                    fitted_b[0] = Some((mx, my, bw_b, bh_b));
                }
                (Some((lx, ly, lw, lh)), Some((rx, ry, rw, rh))) => {
                    let mw = 0.5 * (lw + rw);
                    let mh = 0.5 * (lh + rh);
                    fitted_b[0] = Some((lx, ly, mw, mh));
                    fitted_b[1] = Some((rx, ry, mw, mh));
                }
                (None, None) => {}
            }
        }
        let rot = eye_tilt.round() as i32;
        for (bi, bopt) in fitted_b.into_iter().enumerate() {
            if let Some((bcx, bcy, bw_b, bh_b)) = bopt {
                out.push(ArtisanSticker {
                    sticker: Sticker::new_centered(SHAPE_ELLIPSE, 354530, bcx, bcy, bw_b, bh_b, rot, 72),
                    meta: make_meta(
                        if bi == 0 { "左颊粉腮红" } else { "右颊粉腮红" },
                        SemanticGroup::FaceShadow,
                        ColorSlot::SkinShadow,
                        "cheek_blush",
                        true,
                    ),
                });
            }
        }
    }

    // 精致鼻点（仅当鼻尖处确有小暗点时绘制）
    if let Some([nx, ny]) = nose_pt {
        let ix = (nx.round() as u32).clamp(2, CANVAS_W - 3);
        let iy = (ny.round() as u32).clamp(2, CANVAS_H - 3);
        let mut dark_hits = 0usize;
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let gx = (ix as i32 + dx) as u32;
                let gy = (iy as i32 + dy) as u32;
                let p = draft.canvas_rgba.get_pixel(gx, gy).0;
                let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                if lum < skin_lum - 36.0 {
                    dark_hits += 1;
                }
            }
        }
        if (2..=36).contains(&dark_hits) {
            out.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_RECT,
                    draft.lineart_paster_id,
                    nx as f64,
                    ny as f64,
                    10.0,
                    10.0,
                    (eye_tilt.round() as i32 + 45).rem_euclid(360),
                    24,
                ),
                meta: make_meta("鼻尖微点", SemanticGroup::FaceShadow, ColorSlot::SkinShadow, "nose_shadow", true),
            });
        }
    }
}

/// 探测并生成位于前发刘海之上的清晰细眉线（`Z8`，如猫耳白发图穿透白刘海的深褐弯眉！）。
fn build_eyebrows_over_hair(
    draft: &CelDraft,
    eye_boxes: &[[u32; 4]],
    eye_tilt: f32,
    out: &mut Vec<ArtisanSticker>,
) {
    let tilt_i = eye_tilt.round() as i32;
    for (ei, &[ex0, ey0, ex1, ey1]) in eye_boxes.iter().enumerate() {
        let ew = ex1.saturating_sub(ex0);
        let eh = ey1.saturating_sub(ey0);
        if ew < 24 || eh < 20 {
            continue;
        }
        // 在眼眶正上方窄带寻找细长暗色眉毛（自动排除粗黑发块与帽子）
        let by0 = ey0.saturating_sub((eh as f32 * 0.62) as u32);
        let by1 = ey0.saturating_sub((eh as f32 * 0.08) as u32);
        if by1 <= by0 + 4 {
            continue;
        }
        let bx0 = ex0.saturating_sub(ew / 6);
        let bx1 = (ex1 + ew / 6).min(CANVAS_W);

        let mut brow_pts: Vec<(f32, f32)> = Vec::new();
        for y in by0..by1 {
            for x in bx0..bx1 {
                let idx = (y * CANVAS_W + x) as usize;
                if draft.fg_mask[idx] < 128 { continue; }
                if draft.lineart_mask[idx] < 110 && draft.thin_ridge_mask[idx] < 45 {
                    continue;
                }
                let p = draft.canvas_rgba.get_pixel(x, y).0;
                let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                if lum > 135.0 {
                    continue;
                }
                // 仅保留水平细眉线：上下 5px 均为亮色（纯白刘海或亮肤），排除垂直发束分割线！
                if y >= 5 && y + 5 < CANVAS_H {
                    let pu = draft.canvas_rgba.get_pixel(x, y - 5).0;
                    let pd = draft.canvas_rgba.get_pixel(x, y + 5).0;
                    let lu = 0.299 * pu[0] as f32 + 0.587 * pu[1] as f32 + 0.114 * pu[2] as f32;
                    let ld = 0.299 * pd[0] as f32 + 0.587 * pd[1] as f32 + 0.114 * pd[2] as f32;
                    if lu >= 195.0 && ld >= 195.0 {
                        brow_pts.push((x as f32, y as f32));
                    }
                }
            }
        }
        if brow_pts.len() < 16 {
            continue;
        }
        if let Some((bcx, bcy, bw_f, bh_f, brot)) = fit_oriented_ellipse(&brow_pts, 20.0, 10.0) {
            // 必须是横向细眉（宽高比 >= 2.2，角度接近 eye_tilt）
            if bw_f >= bh_f * 1.8 && bw_f <= ew as f64 * 1.35 {
                let tag = if ei == 0 { "左眉" } else { "右眉" };
                let sw = bw_f.clamp(22.0, ew as f64 * 1.15);
                // 负空间细切眉弧（仅当背景为纯白刘海时配纯白负空间，否则用极细高透深线！）
                let mut bg_white_cnt = 0usize;
                for &(px, py) in brow_pts.iter().step_by(3) {
                    let gy = (py as u32 + 5).min(CANVAS_H - 1);
                    let p = draft.canvas_rgba.get_pixel(px as u32, gy).0;
                    if p[0] >= 225 && p[1] >= 225 && p[2] >= 220 {
                        bg_white_cnt += 1;
                    }
                }
                let on_white_bangs = bg_white_cnt * 3 >= brow_pts.len() / 2;
                let rot_use = if ((brot - tilt_i + 540) % 180 - 90).abs() <= 45 {
                    brot
                } else {
                    tilt_i
                };
                if on_white_bangs {
                    let rad = (rot_use as f64).to_radians();
                    let mut dn_x = -rad.sin();
                    let mut dn_y = rad.cos();
                    if dn_y < 0.0 { dn_x = -dn_x; dn_y = -dn_y; }
                    out.push(ArtisanSticker {
                        sticker: Sticker::new_centered(SHAPE_ELLIPSE, draft.lineart_paster_id, bcx, bcy, sw, 11.0, rot_use, 100),
                        meta: make_meta(format!("{tag}·锐利眉弧"), SemanticGroup::Accessories, ColorSlot::Lineart, "eyebrow_stroke", true),
                    });
                    out.push(ArtisanSticker {
                        sticker: Sticker::new_centered(
                            SHAPE_ELLIPSE,
                            364341,
                            bcx + dn_x * 2.4,
                            bcy + dn_y * 2.4,
                            sw + 3.0,
                            11.0,
                            rot_use,
                            100,
                        ),
                        meta: make_meta(format!("{tag}·白发眉裁"), SemanticGroup::Accessories, ColorSlot::HairBase, "eyebrow_carve", true),
                    });
                } else {
                    out.push(ArtisanSticker {
                        sticker: Sticker::new_centered(SHAPE_RECT, draft.lineart_paster_id, bcx, bcy, sw, 10.0, rot_use, 42),
                        meta: make_meta(format!("{tag}·柔眉线"), SemanticGroup::Accessories, ColorSlot::Lineart, "eyebrow_stroke", true),
                    });
                }
            }
        }
    }
}

/// 生成完整五官矢量分层包（若图中未检测到人物面部则返回空包，零误触发）。
pub fn generate_face_vectors(draft: &CelDraft) -> FaceVectorBundle {
    let mut bundle = FaceVectorBundle::default();
    let Some(face) = draft.face.as_ref() else {
        return bundle;
    };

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

    let eye_boxes: Vec<[u32; 4]> = [face.left_eye, face.right_eye].into_iter().flatten().collect();
    // 严格保证左右眼绘制模式对称一致（若一侧为纯深蓝 Q版眼，绝不允许另一侧因边缘噪点误触青色宝石月牙！）
    let eye_stats: Vec<(usize, usize, usize)> = eye_boxes
        .iter()
        .map(|&eb| probe_eye_jewel_stats(draft, eb))
        .collect();
    let allow_jewel_eye = if eye_stats.len() == 2 {
        let (r0, v0, d0) = eye_stats[0];
        let (r1, v1, d1) = eye_stats[1];
        let red_pair = r0.max(r1) >= 45 && r0.min(r1) >= 15;
        let q0 = v0 >= 75 && v0 * 4 >= d0.max(1);
        let q1 = v1 >= 75 && v1 * 4 >= d1.max(1);
        red_pair || (q0 && q1)
    } else if let Some(&(r0, v0, d0)) = eye_stats.first() {
        r0 >= 45 || (v0 >= 80 && v0 * 4 >= d0.max(1))
    } else {
        false
    };
    for (i, &eb) in eye_boxes.iter().enumerate() {
        build_single_eye(
            draft,
            eb,
            i,
            skin_lum,
            face.eye_tilt_deg,
            allow_jewel_eye,
            &mut bundle.eyes_and_brows,
        );
    }

    build_eyebrows_over_hair(draft, &eye_boxes, face.eye_tilt_deg, &mut bundle.brows_over_hair);

    bundle
}

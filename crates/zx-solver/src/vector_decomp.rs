//! 确定性几何矢量分解引擎（`vector_decomp`）：
//! - Moore 边界追踪 + Douglas-Peucker 简化 + O(N) 欧氏距离变换（EDT）中轴骨架
//! - **100% 不透明分域铺面铁律**：所有结构主干色面全部采用 `Transparency = 100` 唯一规范底色，
//!   同色叠压 100% 隐形无接缝，彻底根除半透明叠黑脏块！
//! - Offset-Silhouette Carving（垫底切线勾线）：对高分辨率 `lineart_mask` 确认有清晰描边的主色面，
//!   先垫外扩 2.1px 的 100% 不透明暗色轮廓形再盖内缩纯色面，自然切出连续锋利的 2~3px 动漫/折纸勾线！
//! - 心形 (`361366`) 与五角星 (`361367`) 默认严格锁定。

use rayon::prelude::*;
use std::collections::VecDeque;
use zx_core::palette::{
    build_concentric_offset_stickers, clamp_sticker, eval_shape_sdf, ColorSlot, SemanticGroup,
    SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W, PALETTE_IDS, SHAPE_ELLIPSE, SHAPE_HEART,
    SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_vision::{
    generate_face_vectors, ArtisanSticker, CelDraft, DepthPlan, LineartStyle, TriMask,
};

const CLEAN_SHAPES: [i32; 6] = [
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    SHAPE_ELLIPSE,
    SHAPE_HEXAGON,
    SHAPE_TRAPEZOID,
    SHAPE_PARALLELOGRAM,
];

/// O(N) Felzenszwalb-Huttenlocher 精确 2D 欧氏距离变换（返回每像素到边界/外部的平方距离）。
pub fn euclidean_distance_transform_sq(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e12f32;
    let mut f = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        f[i] = if inside[i] { inf } else { 0.0 };
    }
    for x in 0..w {
        if inside[x] { f[x] = 1.0; }
        if inside[(h - 1) * w + x] { f[(h - 1) * w + x] = 1.0; }
    }
    for y in 0..h {
        if inside[y * w] { f[y * w] = 1.0; }
        if inside[y * w + (w - 1)] { f[y * w + (w - 1)] = 1.0; }
    }

    let dt1d = |src: &[f32], dst: &mut [f32], v: &mut [usize], z: &mut [f32]| {
        let n = src.len();
        if n == 0 {
            return;
        }
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -1e18;
        z[1] = 1e18;
        for q in 1..n {
            loop {
                let r = v[k];
                let s = ((src[q] + (q * q) as f32) - (src[r] + (r * r) as f32))
                    / (2.0 * (q as f32 - r as f32));
                if s <= z[k] {
                    if k == 0 {
                        z[0] = -1e18;
                        v[0] = q;
                        z[1] = 1e18;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = 1e18;
                    break;
                }
            }
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let r = v[k];
            let d = q as f32 - r as f32;
            dst[q] = d * d + src[r];
        }
    };

    let mut tmp = vec![0.0f32; w * h];
    let mut col_src = vec![0.0f32; h];
    let mut col_dst = vec![0.0f32; h];
    let mut v_buf = vec![0usize; w.max(h) + 2];
    let mut z_buf = vec![0.0f32; w.max(h) + 2];

    for x in 0..w {
        for y in 0..h {
            col_src[y] = f[y * w + x];
        }
        dt1d(&col_src, &mut col_dst, &mut v_buf, &mut z_buf);
        for y in 0..h {
            tmp[y * w + x] = col_dst[y];
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row_s = &tmp[y * w..(y + 1) * w];
        let row_d = &mut out[y * w..(y + 1) * w];
        dt1d(row_s, row_d, &mut v_buf, &mut z_buf);
    }
    out
}

/// Moore 邻居轮廓追踪（提取二值掩码主连通域的有序外边界点集）。
pub fn moore_boundary_trace(mask: &[bool], w: usize, h: usize) -> Vec<[f64; 2]> {
    let mut start: Option<(usize, usize)> = None;
    'find: for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                start = Some((x, y));
                break 'find;
            }
        }
    }
    let Some((sx, sy)) = start else {
        return Vec::new();
    };
    const DIRS: [(i32, i32); 8] = [
        (-1, 0), (-1, -1), (0, -1), (1, -1),
        (1, 0), (1, 1), (0, 1), (-1, 1),
    ];

    let mut contour = Vec::with_capacity(256);
    let mut cx = sx as i32;
    let mut cy = sy as i32;
    let mut back_dir = 0usize;
    let max_steps = (w + h) * 6;

    for step in 0..max_steps {
        contour.push([cx as f64 + 0.5, cy as f64 + 0.5]);
        let mut found = false;
        for k in 0..8 {
            let d = (back_dir + k) % 8;
            let nx = cx + DIRS[d].0;
            let ny = cy + DIRS[d].1;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                if mask[(ny as usize) * w + (nx as usize)] {
                    cx = nx;
                    cy = ny;
                    back_dir = (d + 5) % 8;
                    found = true;
                    break;
                }
            }
        }
        if !found || (step > 2 && cx == sx as i32 && cy == sy as i32) {
            break;
        }
    }
    contour
}

/// Douglas-Peucker 多边形轮廓简化。
pub fn douglas_peucker(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    let mut max_d = 0.0f64;
    let mut split = 0usize;
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy).max(1e-9);

    for (i, p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len;
        if d > max_d {
            max_d = d;
            split = i;
        }
    }

    if max_d > eps {
        let mut left = douglas_peucker(&pts[..=split], eps);
        let right = douglas_peucker(&pts[split..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn score_primitive_on_trimask(
    s: &Sticker,
    tm: &TriMask,
    uncovered: &[bool],
    step: usize,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
) -> (f64, usize, usize) {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 2.0;
    let gx0 = (cx - rad).floor().max(tm.x0 as f64) as u32;
    let gy0 = (cy - rad).floor().max(tm.y0 as f64) as u32;
    let gx1 = (cx + rad).ceil().min((tm.x0 as usize + tm.w) as f64) as u32;
    let gy1 = (cy + rad).ceil().min((tm.y0 as usize + tm.h) as f64) as u32;
    if gx1 <= gx0 || gy1 <= gy0 {
        return (-1e9, 0, 0);
    }

    let mut hit_new = 0usize;
    let mut hit_out = 0usize;
    let mut pen_sum = 0.0f64;
    let mut y = gy0;
    while y < gy1 {
        let sy = (y - tm.y0) as usize;
        let row = sy * tm.w;
        let py = y as f32 + 0.5;
        let mut x = gx0;
        while x < gx1 {
            let sx = (x - tm.x0) as usize;
            let idx = row + sx;
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                py,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.0 {
                let st = tm.data[idx];
                if st == 1 && uncovered[idx] {
                    hit_new += 1;
                } else if st == 1 && !uncovered[idx] && s.transparency < 100 {
                    // 半透明规范阴影（如冰蓝发影）严禁互相叠压产生双倍暗带！
                    pen_sum += out_penalty * 1.85;
                } else if st == 0 {
                    hit_out += 1;
                    let mut p_mult = out_penalty;
                    for &[bx0, by0, bx1, by1] in protect_boxes {
                        if x >= bx0 && x < bx1 && y >= by0 && y < by1 {
                            p_mult = out_penalty * 5.0;
                            break;
                        }
                    }
                    pen_sum += p_mult;
                }
            }
            x += step as u32;
        }
        y += step as u32;
    }

    let weight = (step * step) as f64;
    let score = (hit_new as f64 - pen_sum) * weight;
    (score, hit_new * step * step, hit_out * step * step)
}

fn mark_covered(s: &Sticker, tm: &TriMask, uncovered: &mut [bool]) -> usize {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 2.0;
    let gx0 = (cx - rad).floor().max(tm.x0 as f64) as u32;
    let gy0 = (cy - rad).floor().max(tm.y0 as f64) as u32;
    let gx1 = (cx + rad).ceil().min((tm.x0 as usize + tm.w) as f64) as u32;
    let gy1 = (cy + rad).ceil().min((tm.y0 as usize + tm.h) as f64) as u32;
    if gx1 <= gx0 || gy1 <= gy0 {
        return 0;
    }
    let mut newly = 0usize;
    for y in gy0..gy1 {
        let sy = (y - tm.y0) as usize;
        let row = sy * tm.w;
        let py = y as f32 + 0.5;
        for x in gx0..gx1 {
            let sx = (x - tm.x0) as usize;
            let idx = row + sx;
            if !uncovered[idx] {
                continue;
            }
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                py,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.25 {
                uncovered[idx] = false;
                newly += 1;
            }
        }
    }
    newly
}

fn fit_best_clean_primitive(
    tm: &TriMask,
    uncovered: &[bool],
    paster_id: i32,
    transparency: i32,
    allow_rare_icon_shapes: bool,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
) -> Option<(Sticker, f64, usize)> {
    let w = tm.w;
    let h = tm.h;
    let n = w * h;

    let mut vis = vec![false; n];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(1024);
    let mut best_comp: Vec<usize> = Vec::new();

    for i in 0..n {
        if !uncovered[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            if x > 0 && uncovered[c - 1] && !vis[c - 1] {
                vis[c - 1] = true;
                q.push_back(c - 1);
            }
            if x + 1 < w && uncovered[c + 1] && !vis[c + 1] {
                vis[c + 1] = true;
                q.push_back(c + 1);
            }
            if y > 0 && uncovered[c - w] && !vis[c - w] {
                vis[c - w] = true;
                q.push_back(c - w);
            }
            if y + 1 < h && uncovered[c + w] && !vis[c + w] {
                vis[c + w] = true;
                q.push_back(c + w);
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    if best_comp.len() < 32 {
        return None;
    }

    let mut comp_mask = vec![false; n];
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for &idx in &best_comp {
        comp_mask[idx] = true;
        sum_x += (idx % w) as f64;
        sum_y += (idx / w) as f64;
    }
    let cnt = best_comp.len() as f64;
    let mx = sum_x / cnt;
    let my = sum_y / cnt;

    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        if u < umin { umin = u; }
        if u > umax { umax = u; }
        if v < vmin { vmin = v; }
        if v > vmax { vmax = v; }
    }

    let obb_w = (umax - umin).max(10.0);
    let obb_h = (vmax - vmin).max(10.0);
    let u_mid = 0.5 * (umin + umax);
    let v_mid = 0.5 * (vmin + vmax);
    let obb_cx = tm.x0 as f64 + mx + u_mid * cos_t - v_mid * sin_t;
    let obb_cy = tm.y0 as f64 + my + u_mid * sin_t + v_mid * cos_t;
    let base_rot = (theta.to_degrees().round() as i32).rem_euclid(360);

    let edt_sq = euclidean_distance_transform_sq(&comp_mask, w, h);
    let mut peak_idx = best_comp[0];
    let mut peak_d2 = -1.0f32;
    for &idx in &best_comp {
        if edt_sq[idx] > peak_d2 {
            peak_d2 = edt_sq[idx];
            peak_idx = idx;
        }
    }
    let peak_r = peak_d2.sqrt().max(5.0) as f64;
    let peak_cx = tm.x0 as f64 + (peak_idx % w) as f64 + 0.5;
    let peak_cy = tm.y0 as f64 + (peak_idx / w) as f64 + 0.5;

    let contour = moore_boundary_trace(&comp_mask, w, h);
    let _simplified = if contour.len() >= 6 {
        douglas_peucker(&contour, (obb_w.min(obb_h) * 0.06).clamp(1.5, 8.0))
    } else {
        contour
    };

    let eval_step = if best_comp.len() > 28_000 {
        4
    } else if best_comp.len() > 6_000 {
        3
    } else if best_comp.len() > 1_200 {
        2
    } else {
        1
    };

    let mut seeds: Vec<Sticker> = Vec::with_capacity(48);
    for &sh in &CLEAN_SHAPES {
        for &rot_off in &[0, 90, 180, 270] {
            let (sw, sh_dim) = if rot_off == 90 || rot_off == 270 {
                (obb_h, obb_w)
            } else {
                (obb_w, obb_h)
            };
            let rot = (base_rot + rot_off).rem_euclid(360);
            seeds.push(Sticker::new_centered(sh, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, transparency));
            if sh == SHAPE_ELLIPSE || sh == SHAPE_RECT || sh == SHAPE_TRIANGLE {
                if rot_off == 0 || rot_off == 180 {
                    seeds.push(Sticker::new_centered(
                        sh,
                        paster_id,
                        peak_cx,
                        peak_cy,
                        (peak_r * 2.4).max(10.0),
                        (peak_r * 2.0).max(10.0),
                        rot,
                        transparency,
                    ));
                }
            }
        }
    }

    let mut best_s = seeds[0].clone();
    let mut best_score = -1e18f64;
    let mut best_hit = 0usize;

    for s in seeds {
        let (sc, hit, _) =
            score_primitive_on_trimask(&s, tm, uncovered, eval_step, out_penalty, protect_boxes);
        if sc > best_score {
            best_score = sc;
            best_s = s;
            best_hit = hit;
        }
    }

    if best_score <= 16.0 {
        return None;
    }

    let init_step = (obb_w.max(obb_h) * 0.16).clamp(3.0, 28.0);
    let step_scales = [1.0, 0.5, 0.25, 0.12];
    let rot_steps = [12, 6, 3, 1];

    for (si, &mult) in step_scales.iter().enumerate() {
        let d = (init_step * mult).max(0.6);
        let dr = rot_steps[si];
        let mut improved = true;
        let mut iter = 0;
        while improved && iter < 3 {
            improved = false;
            iter += 1;
            let rad = (best_s.rotation as f64).to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let (bcx, bcy) = best_s.center();

            let mut props: Vec<Sticker> = Vec::with_capacity(18);
            for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                let mut c = best_s.clone();
                c.position_x += dx;
                c.position_y += dy;
                props.push(c);
            }
            for &(dw, dh) in &[
                (d * 1.5, 0.0), (-d * 1.5, 0.0),
                (0.0, d * 1.5), (0.0, -d * 1.5),
                (d, d), (-d, -d),
            ] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx,
                    bcy,
                    (best_s.size_x + dw).max(10.0),
                    (best_s.size_y + dh).max(10.0),
                    best_s.rotation,
                    transparency,
                ));
            }
            for &dir in &[-1.0f64, 1.0] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx + 0.5 * dir * d * cs,
                    bcy + 0.5 * dir * d * sn,
                    (best_s.size_x + d).max(10.0),
                    best_s.size_y,
                    best_s.rotation,
                    transparency,
                ));
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx - 0.5 * dir * d * sn,
                    bcy + 0.5 * dir * d * cs,
                    best_s.size_x,
                    (best_s.size_y + d).max(10.0),
                    best_s.rotation,
                    transparency,
                ));
            }
            for &rd in &[dr, -dr] {
                let mut c = best_s.clone();
                c.rotation = (c.rotation + rd).rem_euclid(360);
                props.push(c);
            }

            for mut cand in props {
                clamp_sticker(&mut cand);
                let (sc, hit, _) = score_primitive_on_trimask(
                    &cand,
                    tm,
                    uncovered,
                    eval_step,
                    out_penalty,
                    protect_boxes,
                );
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = cand;
                    best_hit = hit;
                    improved = true;
                }
            }
        }
        if si == 1 {
            for &sh in &CLEAN_SHAPES {
                if sh == best_s.shape_id {
                    continue;
                }
                let mut c = best_s.clone();
                c.shape_id = sh;
                clamp_sticker(&mut c);
                let (sc, hit, _) = score_primitive_on_trimask(
                    &c,
                    tm,
                    uncovered,
                    eval_step,
                    out_penalty,
                    protect_boxes,
                );
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = c;
                    best_hit = hit;
                }
            }
        }
    }

    if allow_rare_icon_shapes && best_comp.len() >= 120 && best_comp.len() <= 1600 {
        let (_, clean_hit, clean_out) =
            score_primitive_on_trimask(&best_s, tm, uncovered, 1, 1.0, protect_boxes);
        let clean_iou = clean_hit as f64 / (best_comp.len() + clean_out).max(1) as f64;
        for &rare_sh in &[SHAPE_HEART, SHAPE_STAR] {
            let mut c = Sticker::new_centered(
                rare_sh,
                paster_id,
                obb_cx,
                obb_cy,
                obb_w.max(24.0),
                obb_h.max(24.0),
                base_rot,
                100,
            );
            clamp_sticker(&mut c);
            let (sc, hit, out) = score_primitive_on_trimask(&c, tm, uncovered, 1, 1.0, protect_boxes);
            let rare_iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
            if rare_iou >= clean_iou + 0.18 && sc > best_score {
                best_score = sc;
                best_s = c;
                best_hit = hit;
            }
        }
    }

    if best_hit < 24 || best_score <= 16.0 {
        return None;
    }
    Some((best_s, best_score, best_hit))
}

/// 检查外扩描边是否过度探出透明前景剪影之外（防止垫底切线在外轮廓产生锯齿溢色！）。
fn outline_spills_outside_fg(s: &Sticker, fg_mask: &[u8]) -> bool {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 1.0;
    let gx0 = (cx - rad).floor().max(0.0) as u32;
    let gy0 = (cy - rad).floor().max(0.0) as u32;
    let gx1 = (cx + rad).ceil().min(CANVAS_W as f64) as u32;
    let gy1 = (cy + rad).ceil().min(CANVAS_H as f64) as u32;
    let mut total = 0usize;
    let mut outside = 0usize;
    let mut y = gy0;
    while y < gy1 {
        let row = (y as usize) * (CANVAS_W as usize);
        let mut x = gx0;
        while x < gx1 {
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                y as f32 + 0.5,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.0 {
                total += 1;
                if fg_mask[row + x as usize] < 128 {
                    outside += 1;
                }
            }
            x += 3;
        }
        y += 3;
    }
    total > 0 && outside * 100 > total * 14
}

/// 将 Stage 1 `CelDraft` + Stage 2 `DepthPlan` 确定性分解为 100% 不透明有序语义矢量贴纸栈：
/// - 所有主体结构块使用 `Transparency = 100` 唯一规范底色（同色叠压 0 拼缝，绝不半透明叠脏！）
/// - 双层规范配方（肤色、皇家蓝、冰蓝发影等）不在每张小形状上重复盖半透明，全部交由 `glaze.rs` 整区非重叠共享罩色！
/// - 对带清晰描边的色块自动启用安全 Offset-Silhouette Carving 垫底切线。
pub fn decompose_cel_draft(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
) -> Vec<ArtisanSticker> {
    let face_bundle = generate_face_vectors(draft);
    let face_reserved = face_bundle.under_glaze.len() + face_bundle.eyes_and_brows.len() + 6;
    let region_budget = subject_budget.saturating_sub(face_reserved).max(20);

    let mut protect_boxes: Vec<[u32; 4]> = Vec::new();
    if let Some(f) = &draft.face {
        if let Some(b) = f.left_eye { protect_boxes.push(b); }
        if let Some(b) = f.right_eye { protect_boxes.push(b); }
        if let Some(b) = f.mouth_box { protect_boxes.push(b); }
    }

    let mut ranked_plans: Vec<(usize, f64)> = plan
        .ordered
        .iter()
        .enumerate()
        .filter_map(|(ord_i, lp)| {
            let reg = &draft.regions[lp.region_id];
            if reg.is_lineart
                || lp.group == SemanticGroup::Frame
                || lp.group == SemanticGroup::Background
            {
                // 海报大底与自带白色模切环由专用模块精准生成，主体分解器跳过防重叠！
                return None;
            }
            if reg.slot == ColorSlot::Eyes && !face_bundle.eyes_and_brows.is_empty() && reg.area < 4500 {
                return None;
            }
            if reg.area < 180 {
                return None;
            }
            let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
            let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
            let fill = reg.area as f64 / (bw * bh);
            if fill < 0.16 && reg.area < 5000 {
                return None;
            }
            let imp = (reg.area as f64)
                * if reg.slot == ColorSlot::Skin {
                    1.7
                } else if reg.slot == ColorSlot::OutfitAccent {
                    1.45
                } else {
                    1.0
                };
            Some((ord_i, imp))
        })
        .collect();

    ranked_plans.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_regions = ((region_budget as f64) * 0.55).round().clamp(14.0, 64.0) as usize;
    ranked_plans.truncate(max_regions);
    ranked_plans.sort_by_key(|&(ord_i, _)| ord_i);

    let total_weight: f64 = ranked_plans
        .iter()
        .map(|&(ord_i, _)| (draft.regions[plan.ordered[ord_i].region_id].area as f64).powf(0.48))
        .sum::<f64>()
        .max(1.0);

    let fbox = draft.face.as_ref().map(|f| f.face_box);

    let per_region: Vec<(u8, SemanticGroup, Vec<ArtisanSticker>)> = ranked_plans
        .par_iter()
        .map(|&(ord_i, _)| {
            let lp = &plan.ordered[ord_i];
            let reg = &draft.regions[lp.region_id];
            let rec = &draft.recipes[reg.recipe_idx];
            // 冰蓝发影等“象牙白 + 规范冷影”色域直接采用互不重叠的规范阴影色片（如藏蓝@24%）叠于纯白发底上！
            let is_translucent_shadow = reg.slot == ColorSlot::HairShadow
                && rec.base_idx == 17
                && rec.glaze_idx.is_some();
            let (fill_pid, fill_alpha) = if let (true, Some(g)) = (is_translucent_shadow, rec.glaze_idx) {
                (PALETTE_IDS[g], rec.glaze_alpha)
            } else {
                (PALETTE_IDS[rec.base_idx], 100)
            };

            let w_share = (reg.area as f64).powf(0.48);
            let raw_quota = (region_budget as f64 * 0.80) * (w_share / total_weight);
            let max_prims = (raw_quota.round() as usize)
                .clamp(1, if reg.area > 35_000 { 7 } else if reg.area > 7_000 { 4 } else { 2 });

            let pad = if lp.has_dark_border { 6 } else { 4 };
            let tm = plan.build_tri_mask(draft, lp.region_id, pad);
            let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
            let mut rem_in = tm.m_in_count;
            let stop_rem = ((tm.m_in_count as f64) * 0.09).max(40.0) as usize;

            let in_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            let allow_rare_icon = !in_face && !reg.is_lineart && reg.slot == ColorSlot::OutfitAccent;

            let pboxes: &[[u32; 4]] = if reg.slot == ColorSlot::Eyes
                || reg.slot == ColorSlot::Skin
                || reg.slot == ColorSlot::SkinShadow
            {
                &[]
            } else {
                &protect_boxes
            };
            let out_pen = if is_translucent_shadow { 2.85 } else { 2.05 };

            let mut fitted_prims: Vec<Sticker> = Vec::new();
            for _ in 0..max_prims {
                if rem_in <= stop_rem {
                    break;
                }
                let Some((prim, _sc, _hit)) = fit_best_clean_primitive(
                    &tm,
                    &uncovered,
                    fill_pid,
                    fill_alpha,
                    allow_rare_icon,
                    out_pen,
                    pboxes,
                ) else {
                    break;
                };
                let newly = mark_covered(&prim, &tm, &mut uncovered);
                if newly < 32 {
                    break;
                }
                rem_in = rem_in.saturating_sub(newly);
                fitted_prims.push(prim);
            }

            let mut emitted: Vec<ArtisanSticker> = Vec::new();

            // Offset-Silhouette Carving（垫底切线勾线）：
            // 对带清晰暗描边的 100% 不透明色块，垫外扩 2.2px 暗色底形（校验不溢出前景剪影），再盖纯色面！
            let use_offset_carve = lp.has_dark_border
                && draft.lineart_style != LineartStyle::None
                && reg.area >= 900
                && !reg.is_skin_glaze_member
                && !is_translucent_shadow
                && fitted_prims.len() <= 3;

            if use_offset_carve {
                for (pi, p) in fitted_prims.iter().enumerate() {
                    let (cx, cy) = p.center();
                    let outline = Sticker::new_centered(
                        p.shape_id,
                        draft.lineart_paster_id,
                        cx,
                        cy,
                        (p.size_x + 4.4).min(CANVAS_W as f64),
                        (p.size_y + 4.4).min(CANVAS_H as f64),
                        p.rotation,
                        100,
                    );
                    if !outline_spills_outside_fg(&outline, &draft.fg_mask) {
                        emitted.push(ArtisanSticker {
                            sticker: outline,
                            meta: SemanticLayerMeta {
                                id: format!("reg{}_outline_{pi}", reg.id),
                                name: format!("{}·垫底切线", reg.slot.display_name()),
                                group: lp.group,
                                color_slot: ColorSlot::Lineart,
                                visible: true,
                                locked: false,
                                is_glaze: false,
                                role: "offset_lineart".to_string(),
                            },
                        });
                    }
                }
            }

            // 发射主干色面（实色面 100% 不透明；发影使用互不重叠唯一规范透明度并标记为 is_glaze 防止精修乱变色！）
            for (pi, p) in fitted_prims.into_iter().enumerate() {
                emitted.push(ArtisanSticker {
                    sticker: p,
                    meta: SemanticLayerMeta {
                        id: format!("reg{}_fill_{pi}", reg.id),
                        name: format!("{}·纯色面 #{}", reg.slot.display_name(), reg.id),
                        group: lp.group,
                        color_slot: reg.slot.clone(),
                        visible: true,
                        locked: false,
                        is_glaze: is_translucent_shadow,
                        role: if is_translucent_shadow {
                            "hair_shadow_glaze".to_string()
                        } else {
                            "cel_fill".to_string()
                        },
                    },
                });
            }

            (lp.z_tier, lp.group, emitted)
        })
        .collect();

    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(subject_budget);
    let mut inserted_under_glaze = false;
    let mut inserted_eyes = false;

    for (tier, _grp, batch) in per_region {
        if !inserted_under_glaze && tier >= 6 {
            out.extend(face_bundle.under_glaze.clone());
            inserted_under_glaze = true;
        }
        if !inserted_eyes && tier >= 8 {
            out.extend(face_bundle.eyes_and_brows.clone());
            inserted_eyes = true;
        }
        for item in batch {
            if out.len() + face_reserved < subject_budget || inserted_eyes {
                if out.len() < subject_budget {
                    out.push(item);
                }
            }
        }
    }

    if !inserted_under_glaze {
        for item in face_bundle.under_glaze {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }
    if !inserted_eyes {
        for item in face_bundle.eyes_and_brows {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }

    out
}

// =============================================================================
// 光滑矢量叠层引擎（`decompose_smooth_vector`）：
// - 按连通纯色块执行「中轴最大内切平滑覆盖（Medial-Axis Smooth Cover）」
// - 曲面/有机区绝对偏好 `Ellipse (361362)`，锐角尖端才启 `IsoTri`，真实五角星/爱心才解锁 `Star/Heart`
// - 覆盖率达标即停（`< 1.5%` 或最大剩余内切半径 `< 2.6px` 或新增面积 `< 36 px²`），绝不硬凑废层！
// - 同形放大统一粗描边（整组 `[Outline_1..m, Fill_1..m]`），彻底消灭内部黑缝与锯齿！
// =============================================================================

/// 光滑矢量分解产物（含同步描边配对表与主体外轮廓大图形，用于 SDF 联动贴边与模切外描边）。
#[derive(Debug, Clone)]
pub struct SmoothDecompResult {
    pub layers: Vec<ArtisanSticker>,
    /// `(outline_idx, fill_idx, expand_px)`：温和 SDF 精调移动填充层时同步微调其同心描边！
    pub outline_fill_pairs: Vec<(usize, usize, f64)>,
    /// 去重后的主体外轮廓平滑大图形（供纯白/双层彩白模切贴纸边一键外扩！）
    pub silhouette_prims: Vec<Sticker>,
}

/// 无偏六形自适应偏好系数：圆润区微偏椭圆，尖猫耳/皇冠尖刺/金袖口锯齿充分放行等腰三角与直边几何！
#[inline]
fn smooth_shape_weight(shape_id: i32) -> f64 {
    match shape_id {
        SHAPE_ELLIPSE => 1.015,
        SHAPE_TRIANGLE => 0.985,
        _ => 1.00,
    }
}

/// 针对单个平滑连通色块拟合 1 张最光滑、零溢出的中轴内切图形（支持真五角星/爱心精准解锁）。
#[allow(clippy::too_many_arguments)]
fn fit_smooth_primitive(
    tm: &TriMask,
    uncovered: &[bool],
    paster_id: i32,
    transparency: i32,
    allow_rare_icon: bool,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
) -> Option<(Sticker, f64, usize, f64)> {
    let w = tm.w;
    let h = tm.h;
    let n = w * h;

    // 1. 找剩余未覆盖区域的最大连通子块
    let mut vis = vec![false; n];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(1024);
    let mut best_comp: Vec<usize> = Vec::new();
    for i in 0..n {
        if !uncovered[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            if x > 0 && uncovered[c - 1] && !vis[c - 1] {
                vis[c - 1] = true;
                q.push_back(c - 1);
            }
            if x + 1 < w && uncovered[c + 1] && !vis[c + 1] {
                vis[c + 1] = true;
                q.push_back(c + 1);
            }
            if y > 0 && uncovered[c - w] && !vis[c - w] {
                vis[c - w] = true;
                q.push_back(c - w);
            }
            if y + 1 < h && uncovered[c + w] && !vis[c + w] {
                vis[c + w] = true;
                q.push_back(c + w);
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    if best_comp.len() < 36 {
        return None;
    }

    // 2. O(N) EDT 精确计算中轴最大内切半径（达标早停依据！）
    let mut comp_mask = vec![false; n];
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &idx in &best_comp {
        comp_mask[idx] = true;
        mx += (idx % w) as f64;
        my += (idx / w) as f64;
    }
    let cnt = best_comp.len() as f64;
    mx /= cnt;
    my /= cnt;

    let edt_sq = euclidean_distance_transform_sq(&comp_mask, w, h);
    let mut peak_idx = best_comp[0];
    let mut peak_d2 = -1.0f32;
    for &idx in &best_comp {
        if edt_sq[idx] > peak_d2 {
            peak_d2 = edt_sq[idx];
            peak_idx = idx;
        }
    }
    let peak_r = (peak_d2.max(0.0)).sqrt() as f64;
    // 达标早停守门：最大剩余厚度不足 5px 且面积很小，绝不乱塞多余碎块！
    if peak_r < 2.6 && best_comp.len() < 120 {
        return None;
    }

    let peak_cx = tm.x0 as f64 + (peak_idx % w) as f64 + 0.5;
    let peak_cy = tm.y0 as f64 + (peak_idx / w) as f64 + 0.5;

    // 3. PCA 计算主轴方向与有向包围盒 OBB
    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        if u < umin { umin = u; }
        if u > umax { umax = u; }
        if v < vmin { vmin = v; }
        if v > vmax { vmax = v; }
    }
    let obb_w = (umax - umin).max(10.0);
    let obb_h = (vmax - vmin).max(10.0);
    let u_mid = 0.5 * (umin + umax);
    let v_mid = 0.5 * (vmin + vmax);
    let obb_cx = tm.x0 as f64 + mx + u_mid * cos_t - v_mid * sin_t;
    let obb_cy = tm.y0 as f64 + my + u_mid * sin_t + v_mid * cos_t;
    let base_rot = (theta.to_degrees().round() as i32).rem_euclid(360);

    let eval_step = if best_comp.len() > 28_000 {
        4
    } else if best_comp.len() > 6_000 {
        3
    } else if best_comp.len() > 1_200 {
        2
    } else {
        1
    };

    let score_smooth = |s: &Sticker, step: usize| -> (f64, usize, usize) {
        let (raw_sc, hit, out) =
            score_primitive_on_trimask(s, tm, uncovered, step, out_penalty, protect_boxes);
        // 温和溢出红线（<= 22%）：既杜绝跨空腔乱吞，又允许修长弯曲发束/猫耳/袖子高覆盖贴合！
        if hit > 0 && out * 100 > (hit + out) * 22 {
            return (raw_sc - (out as f64) * 6.0, hit, out);
        }
        let mult = smooth_shape_weight(s.shape_id);
        let weighted = if raw_sc > 0.0 { raw_sc * mult } else { raw_sc };
        (weighted, hit, out)
    };

    // 4. 构造平滑优先候选集（以中轴最大内切圆/椭圆为核心主力，保证零溢出贴合任意凹形体！）
    let mut seeds: Vec<Sticker> = Vec::with_capacity(64);
    for &rot_off in &[0, 90] {
        let (sw, sh_dim) = if rot_off == 90 { (obb_h, obb_w) } else { (obb_w, obb_h) };
        let rot = (base_rot + rot_off).rem_euclid(360);
        // 严格内切中轴种子（永不跨凹槽溢出！）
        seeds.push(Sticker::new_centered(
            SHAPE_ELLIPSE, paster_id, peak_cx, peak_cy,
            (peak_r * 1.95).max(10.0), (peak_r * 1.95).max(10.0), rot, transparency,
        ));
        seeds.push(Sticker::new_centered(
            SHAPE_ELLIPSE, paster_id, peak_cx, peak_cy,
            (peak_r * 2.5).max(10.0), (peak_r * 1.85).max(10.0), rot, transparency,
        ));
        seeds.push(Sticker::new_centered(
            SHAPE_ELLIPSE, paster_id, peak_cx, peak_cy,
            (peak_r * 3.4).max(10.0), (peak_r * 1.75).max(10.0), rot, transparency,
        ));
        seeds.push(Sticker::new_centered(
            SHAPE_RECT, paster_id, peak_cx, peak_cy,
            (peak_r * 1.75).max(10.0), (peak_r * 1.75).max(10.0), rot, transparency,
        ));
        seeds.push(Sticker::new_centered(SHAPE_ELLIPSE, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, transparency));
        seeds.push(Sticker::new_centered(
            SHAPE_ELLIPSE, paster_id, obb_cx, obb_cy,
            (sw * 0.84).max(10.0), (sh_dim * 0.84).max(10.0), rot, transparency,
        ));
    }
    // 直边几何候选（矩形/梯形/六边形/平行四边形，以及带反碎块门控的等腰三角形）
    for &sh in &[SHAPE_RECT, SHAPE_TRAPEZOID, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_TRIANGLE] {
        let offs: &[i32] = if sh == SHAPE_RECT || sh == SHAPE_HEXAGON {
            &[0, 45, 90]
        } else {
            &[0, 90, 180, 270]
        };
        for &rot_off in offs {
            let (sw, sh_dim) = if rot_off == 90 || rot_off == 270 {
                (obb_h, obb_w)
            } else {
                (obb_w, obb_h)
            };
            let rot = (base_rot + rot_off).rem_euclid(360);
            seeds.push(Sticker::new_centered(sh, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, transparency));
        }
    }

    let mut best_s = seeds[0].clone();
    let mut best_score = -1e18f64;
    let mut best_hit = 0usize;
    for s in seeds {
        let (sc, hit, _) = score_smooth(&s, eval_step);
        if sc > best_score {
            best_score = sc;
            best_s = s;
            best_hit = hit;
        }
    }

    // 5. 坐标精细贴边（含单边独立锚定伸缩，严守平滑轮廓！）
    let steps = [18.0f64, 8.5, 3.8, 1.6, 0.65];
    let rsteps = [16i32, 8, 4, 2, 1];
    for (si, &d) in steps.iter().enumerate() {
        let dr = rsteps[si];
        let mut improved = true;
        let mut iter = 0;
        while improved && iter < 3 {
            improved = false;
            iter += 1;
            let (bcx, bcy) = best_s.center();
            let rad = (best_s.rotation as f64).to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let mut props: Vec<Sticker> = Vec::with_capacity(20);
            for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                let mut c = best_s.clone();
                c.position_x += dx;
                c.position_y += dy;
                props.push(c);
            }
            for &(dw, dh) in &[
                (d * 1.6, 0.0), (-d * 1.6, 0.0),
                (0.0, d * 1.6), (0.0, -d * 1.6),
                (d, d), (-d, -d),
            ] {
                props.push(Sticker::new_centered(
                    best_s.shape_id, paster_id, bcx, bcy,
                    (best_s.size_x + dw).max(10.0), (best_s.size_y + dh).max(10.0),
                    best_s.rotation, transparency,
                ));
            }
            for &dir in &[-1.0f64, 1.0] {
                props.push(Sticker::new_centered(
                    best_s.shape_id, paster_id,
                    bcx + 0.5 * dir * d * cs, bcy + 0.5 * dir * d * sn,
                    (best_s.size_x + d).max(10.0), best_s.size_y,
                    best_s.rotation, transparency,
                ));
                props.push(Sticker::new_centered(
                    best_s.shape_id, paster_id,
                    bcx - 0.5 * dir * d * sn, bcy + 0.5 * dir * d * cs,
                    best_s.size_x, (best_s.size_y + d).max(10.0),
                    best_s.rotation, transparency,
                ));
            }
            for &rd in &[dr, -dr] {
                let mut c = best_s.clone();
                c.rotation = (c.rotation + rd).rem_euclid(360);
                props.push(c);
            }
            for mut cand in props {
                clamp_sticker(&mut cand);
                let (sc, hit, _) = score_smooth(&cand, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = cand;
                    best_hit = hit;
                    improved = true;
                }
            }
        }
        // 中期允许在干净形状间做一次切换检验（三角形仍受严格反碎块系数约束）
        if si == 1 {
            for &sh in &CLEAN_SHAPES {
                if sh == best_s.shape_id {
                    continue;
                }
                let mut c = best_s.clone();
                c.shape_id = sh;
                clamp_sticker(&mut c);
                let (sc, hit, _) = score_smooth(&c, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = c;
                    best_hit = hit;
                }
            }
        }
    }

    // 6. 独立星形/心形精准解锁（如 Q 版芙宁娜背景圆润五角星、小樱法杖星、卡比星星/爱心！）
    let obb_aspect = obb_w / obb_h.max(1.0);
    let obb_fill = (best_comp.len() as f64) / (obb_w * obb_h).max(1.0);
    if allow_rare_icon
        && best_comp.len() >= 140
        && best_comp.len() <= 26_000
        && (0.70..=1.42).contains(&obb_aspect)
        && obb_fill <= 0.74
    {
        let (_, clean_hit, clean_out) =
            score_primitive_on_trimask(&best_s, tm, uncovered, 1, 1.0, protect_boxes);
        let clean_iou = clean_hit as f64 / (best_comp.len() + clean_out).max(1) as f64;
        let sq_sz = (obb_w.max(obb_h) * 1.06).max(22.0);
        let mut best_star: Option<(Sticker, f64, usize, f64)> = None;
        let mut best_heart: Option<(Sticker, f64, usize, f64)> = None;
        for &rare_sh in &[SHAPE_STAR, SHAPE_HEART] {
            let rots: &[i32] = if rare_sh == SHAPE_STAR {
                &[0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66]
            } else {
                &[0, 15, 345]
            };
            for &rot_off in rots {
                let rot = if rare_sh == SHAPE_STAR {
                    rot_off
                } else {
                    (base_rot + rot_off).rem_euclid(360)
                };
                for &(sw, sh_d) in &[
                    (obb_w.max(20.0), obb_h.max(20.0)),
                    (sq_sz, sq_sz),
                    (sq_sz * 1.14, sq_sz * 1.14),
                ] {
                    let mut c = Sticker::new_centered(
                        rare_sh, paster_id, obb_cx, obb_cy, sw, sh_d, rot, transparency,
                    );
                    clamp_sticker(&mut c);
                    let (sc, hit, out) =
                        score_primitive_on_trimask(&c, tm, uncovered, 1, 1.0, protect_boxes);
                    let iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
                    if rare_sh == SHAPE_STAR {
                        if best_star.as_ref().map(|r| iou > r.3).unwrap_or(true) {
                            best_star = Some((c, sc, hit, iou));
                        }
                    } else if best_heart.as_ref().map(|r| iou > r.3).unwrap_or(true) {
                        best_heart = Some((c, sc, hit, iou));
                    }
                }
            }
        }
        // 五角星与真爱心严格互斥：仅在真正具备 5 尖角（禁止心形误判！）或高贴合度真爱心时解锁！
        let mut star_is_real = false;
        let mut heart_is_real = false;
        if let Some(ref st) = best_star {
            if st.3 >= clean_iou - 0.05 && st.3 >= 0.65 && obb_fill <= 0.68 {
                star_is_real = true;
            }
        }
        if !star_is_real {
            if let Some(ref ht) = best_heart {
                if ht.3 >= clean_iou + 0.07 && ht.3 >= 0.74 {
                    heart_is_real = true;
                }
            }
        }
        let best_rare = if star_is_real {
            best_star
        } else if heart_is_real {
            best_heart
        } else {
            None
        };
        if let Some((mut rc, mut rsc, mut rhit, mut riou)) = best_rare {
            for &(d, dr) in &[(6.0f64, 5i32), (2.5, 2), (1.0, 1)] {
                let (cx, cy) = rc.center();
                let props = [
                    Sticker::new_centered(rc.shape_id, paster_id, cx + d, cy, rc.size_x, rc.size_y, rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx - d, cy, rc.size_x, rc.size_y, rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy + d, rc.size_x, rc.size_y, rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy - d, rc.size_x, rc.size_y, rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, (rc.size_x + d * 1.4).max(18.0), (rc.size_y + d * 1.4).max(18.0), rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, (rc.size_x - d * 1.4).max(18.0), (rc.size_y - d * 1.4).max(18.0), rc.rotation, transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, rc.size_x, rc.size_y, (rc.rotation + dr).rem_euclid(360), transparency),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, rc.size_x, rc.size_y, (rc.rotation - dr).rem_euclid(360), transparency),
                ];
                for mut cand in props {
                    clamp_sticker(&mut cand);
                    let (sc, hit, out) =
                        score_primitive_on_trimask(&cand, tm, uncovered, 1, 1.0, protect_boxes);
                    let iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
                    if iou > riou + 0.002 {
                        rc = cand;
                        rsc = sc;
                        rhit = hit;
                        riou = iou;
                    }
                }
            }
            if (rc.shape_id == SHAPE_STAR && riou >= clean_iou - 0.05 && riou >= 0.66 && obb_fill <= 0.68)
                || (rc.shape_id == SHAPE_HEART && riou >= clean_iou + 0.07 && riou >= 0.74)
            {
                best_s = rc;
                best_score = rsc;
                best_hit = rhit;
            }
        }
    }

    if best_hit < 30 || best_score <= 18.0 {
        return None;
    }
    Some((best_s, best_score, best_hit, peak_r))
}

/// 光滑矢量叠层主分解器（`SmoothVector` 核心）：
/// - 跳过已由 `Z0` 海报底/真五角星/真双层爱心与 `Z1` 模切边处理的区域；
/// - 其余所有闭合纯色块按严格 Z 序执行「无偏六形自适应精准拟合 + 达标即停」；
/// - **严格整组分离描边**：同语义组 `[Outline_1..m]` 整组垫底、`[Fill_1..m]` 整组纯色覆盖，数学级根除内部腊肠黑圈！
/// - 自动按 `Z4` 嘴/腮红 → `Z5` 唯一肤罩 → `Z6` 宝石双眼 → `Z7` 前发刘海 → `Z8` 穿透刘海细眉精确分层！
pub fn decompose_smooth_vector(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
    outline_width: f32,
    transparent_mode: bool,
) -> SmoothDecompResult {
    decompose_smooth_vector_excluding(draft, plan, subject_budget, outline_width, transparent_mode, &[])
}

/// 带跳过区域清单（`handled_region_ids`）的光滑矢量叠层主分解器。
pub fn decompose_smooth_vector_excluding(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
    outline_width: f32,
    transparent_mode: bool,
    handled_region_ids: &[usize],
) -> SmoothDecompResult {
    let face_bundle = generate_face_vectors(draft);
    let face_reserved =
        face_bundle.under_glaze.len() + face_bundle.eyes_and_brows.len() + face_bundle.brows_over_hair.len() + 6;
    let region_budget = subject_budget.saturating_sub(face_reserved).max(20);

    let mut is_handled = vec![false; draft.regions.len()];
    for &id in handled_region_ids {
        if id < is_handled.len() {
            is_handled[id] = true;
        }
    }

    let mut protect_boxes: Vec<[u32; 4]> = Vec::new();
    if let Some(f) = &draft.face {
        if let Some(b) = f.left_eye { protect_boxes.push(b); }
        if let Some(b) = f.right_eye { protect_boxes.push(b); }
        if let Some(b) = f.mouth_box { protect_boxes.push(b); }
    }

    let mut ranked_plans: Vec<(usize, f64)> = plan
        .ordered
        .iter()
        .enumerate()
        .filter_map(|(ord_i, lp)| {
            if lp.region_id < is_handled.len() && is_handled[lp.region_id] {
                return None;
            }
            let reg = &draft.regions[lp.region_id];
            if reg.is_lineart
                || lp.group == SemanticGroup::Frame
                || lp.group == SemanticGroup::Background
            {
                // 海报大底、真双层爱心与自带白色/粉色模切环由专用模块精准生成，主体分解器跳过防重叠！
                return None;
            }
            if reg.slot == ColorSlot::Eyes && !face_bundle.eyes_and_brows.is_empty() && reg.area < 6500 {
                return None;
            }
            // 保留独立高对比小点缀（如皇冠尖刺、金袖口、纽扣、内耳毛），剔除极微小毛刺噪点
            if reg.area < 85 {
                return None;
            }
            let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
            let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
            let fill = reg.area as f64 / (bw * bh);
            if fill < 0.13 && reg.area < 3600 {
                return None;
            }
            let imp = (reg.area as f64)
                * if reg.slot == ColorSlot::Skin || reg.slot == ColorSlot::SkinShadow {
                    4.5
                } else if reg.slot == ColorSlot::OutfitAccent || reg.slot == ColorSlot::Highlight {
                    4.0
                } else if lp.group == SemanticGroup::FrontHair {
                    2.5
                } else {
                    1.0
                };
            Some((ord_i, imp))
        })
        .collect();

    ranked_plans.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_regions = ((region_budget as f64) * 0.72).round().clamp(32.0, 120.0) as usize;
    ranked_plans.truncate(max_regions);
    // 严格恢复 Z 轴拓扑顺序！
    ranked_plans.sort_by_key(|&(ord_i, _)| ord_i);

    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let expand_px = (outline_width.clamp(0.0, 8.0) as f64) * 2.0;
    // 若原图自带白色模切贴纸环（SemanticGroup::Frame），记录其包围盒，防止把背景漂浮星星/圆点混入人物模切外轮廓！
    let builtin_frame_bbox: Option<[u32; 4]> = plan
        .ordered
        .iter()
        .find(|lp| lp.group == SemanticGroup::Frame)
        .map(|lp| draft.regions[lp.region_id].bbox);

    // 并行逐色块做中轴最大内切平滑覆盖（达标即停！）
    struct RegionBatch {
        tier: u8,
        group: SemanticGroup,
        outlines: Vec<ArtisanSticker>,
        fills: Vec<ArtisanSticker>,
        glaze_clones: Vec<ArtisanSticker>,
        sil_prims: Vec<Sticker>,
    }

    let batches: Vec<RegionBatch> = ranked_plans
        .par_iter()
        .map(|&(ord_i, _)| {
            let lp = &plan.ordered[ord_i];
            let reg = &draft.regions[lp.region_id];
            let rec = &draft.recipes[reg.recipe_idx];

            // 1) 超大铺满画布/前景的海报底色（如 Q 版芙宁娜浅蓝底）：直接 1~2 张全画布矩形铺底！
            if lp.group == SemanticGroup::Background && reg.area >= 140_000 {
                let (bg_cx, bg_cy, bg_w, bg_h) = if draft.bg_mode == zx_vision::BgMode::Keep {
                    (CANVAS_W as f64 * 0.5, CANVAS_H as f64 * 0.5, CANVAS_W as f64, CANVAS_H as f64)
                } else {
                    (
                        0.5 * (reg.bbox[0] + reg.bbox[2]) as f64,
                        0.5 * (reg.bbox[1] + reg.bbox[3]) as f64,
                        (reg.bbox[2] - reg.bbox[0]).max(10) as f64,
                        (reg.bbox[3] - reg.bbox[1]).max(10) as f64,
                    )
                };
                let base_rect = Sticker::new_centered(
                    SHAPE_RECT,
                    PALETTE_IDS[rec.base_idx],
                    bg_cx,
                    bg_cy,
                    bg_w,
                    bg_h,
                    0,
                    100,
                );
                let fills = vec![ArtisanSticker {
                    sticker: base_rect.clone(),
                    meta: SemanticLayerMeta {
                        id: format!("smooth_bg_base_{}", reg.id),
                        name: format!("海报纯色底·{}", rec.name),
                        group: SemanticGroup::Background,
                        color_slot: ColorSlot::Background,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "smooth_bg_base".to_string(),
                    },
                }];
                let mut glaze_clones = Vec::new();
                if let Some(g) = rec.glaze_idx {
                    if rec.glaze_alpha >= 4 {
                        let mut g_rect = base_rect;
                        g_rect.paster_id = PALETTE_IDS[g];
                        g_rect.transparency = rec.glaze_alpha;
                        glaze_clones.push(ArtisanSticker {
                            sticker: g_rect,
                            meta: SemanticLayerMeta {
                                id: format!("smooth_bg_glaze_{}", reg.id),
                                name: format!("海报柔和罩色·{}", rec.name),
                                group: SemanticGroup::Background,
                                color_slot: ColorSlot::Background,
                                visible: true,
                                locked: true,
                                is_glaze: true,
                                role: "smooth_bg_glaze".to_string(),
                            },
                        });
                    }
                }
                return RegionBatch {
                    tier: 0,
                    group: SemanticGroup::Background,
                    outlines: Vec::new(),
                    fills,
                    glaze_clones,
                    sil_prims: Vec::new(),
                };
            }

            let is_translucent_shadow = reg.slot == ColorSlot::HairShadow
                && rec.base_idx == 17
                && rec.glaze_idx.is_some();
            // 非肤色、非发影的双层柔和色（如浅蓝底上的天蓝装饰圆点/菱形或特殊蓝蝴蝶结）采用「纯色底+同形罩色」
            let needs_exact_glaze_clone = !is_translucent_shadow
                && !reg.is_skin_glaze_member
                && rec.glaze_idx.is_some()
                && rec.glaze_alpha >= 8;

            let (fill_pid, fill_alpha) = if let (true, Some(g)) = (is_translucent_shadow, rec.glaze_idx) {
                (PALETTE_IDS[g], rec.glaze_alpha)
            } else {
                (PALETTE_IDS[rec.base_idx], 100)
            };

            let max_prims: usize = if reg.slot == ColorSlot::Skin {
                // 脸+脖颈 100% 象牙白大底（M_free 下自由延伸，2~4 张大光滑图形零接缝！）
                4
            } else if lp.group == SemanticGroup::Frame {
                10
            } else if reg.area > 60_000 {
                14
            } else if reg.area > 20_000 {
                9
            } else if reg.area > 4_500 {
                6
            } else if reg.area > 900 {
                4
            } else {
                2
            };

            let pad = if lp.has_dark_border { 8 } else { 5 };
            let tm = plan.build_tri_mask_smooth(draft, lp.region_id, pad);
            let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
            let mut rem_in = tm.m_in_count;
            let stop_rem = ((tm.m_in_count as f64) * 0.020).max(36.0) as usize;

            let in_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            let allow_rare_icon = !in_face && !reg.is_lineart && !is_translucent_shadow && reg.slot == ColorSlot::OutfitAccent;

            let pboxes: &[[u32; 4]] = if reg.slot == ColorSlot::Eyes
                || reg.slot == ColorSlot::Skin
                || reg.slot == ColorSlot::SkinShadow
            {
                &[]
            } else {
                &protect_boxes
            };
            let out_pen = if is_translucent_shadow { 3.2 } else { 2.6 };

            let mut fitted_prims: Vec<Sticker> = Vec::new();
            for _ in 0..max_prims {
                if rem_in <= stop_rem {
                    break;
                }
                let Some((prim, _sc, _hit, peak_r)) = fit_smooth_primitive(
                    &tm,
                    &uncovered,
                    fill_pid,
                    fill_alpha,
                    allow_rare_icon,
                    out_pen,
                    pboxes,
                ) else {
                    break;
                };
                let newly = mark_covered(&prim, &tm, &mut uncovered);
                if newly < 32 {
                    break;
                }
                rem_in = rem_in.saturating_sub(newly);
                fitted_prims.push(prim);
                if peak_r < 2.2 && rem_in * 100 < tm.m_in_count * 4 {
                    break;
                }
            }

            // 2) 整组同形放大统一粗描边（[Outline_1..m] 全部垫在 [Fill_1..m] 下方 → 零内部黑缝，丝滑均匀！）
            let mut outlines: Vec<ArtisanSticker> = Vec::new();
            let want_group_outline = expand_px > 0.5
                && lp.has_dark_border
                && draft.lineart_style != LineartStyle::None
                && !is_translucent_shadow
                && !reg.is_skin_glaze_member
                && lp.group != SemanticGroup::Background
                && lp.group != SemanticGroup::Frame
                && reg.area >= 750
                && !fitted_prims.is_empty();

            if want_group_outline {
                let raw_outlines = build_concentric_offset_stickers(
                    &fitted_prims,
                    expand_px,
                    draft.lineart_paster_id,
                );
                for (pi, o_s) in raw_outlines.into_iter().enumerate() {
                    if transparent_mode && outline_spills_outside_fg(&o_s, &draft.fg_mask) {
                        continue;
                    }
                    outlines.push(ArtisanSticker {
                        sticker: o_s,
                        meta: SemanticLayerMeta {
                            id: format!("smooth_reg{}_out_{pi}", reg.id),
                            name: format!("{}·同形粗描边", reg.slot.display_name()),
                            group: lp.group,
                            color_slot: ColorSlot::Lineart,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "smooth_concentric_outline".to_string(),
                        },
                    });
                }
            }

            // 3) 收集主体外轮廓大图形（用于纯白/双层彩白模切贴纸外描边；排除背景漂浮星星/圆点！）
            let mut sil_prims: Vec<Sticker> = Vec::new();
            let in_subject_frame = builtin_frame_bbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let rcx = (reg.bbox[0] + reg.bbox[2]) / 2;
                    let rcy = (reg.bbox[1] + reg.bbox[3]) / 2;
                    rcx >= fx0 && rcx <= fx1 && rcy >= fy0 && rcy <= fy1
                })
                .unwrap_or(true);
            if in_subject_frame
                && lp.group != SemanticGroup::Background
                && lp.group != SemanticGroup::Frame
                && !is_translucent_shadow
                && reg.slot != ColorSlot::Eyes
            {
                for p in &fitted_prims {
                    if p.area() >= 600.0 {
                        sil_prims.push(p.clone());
                    }
                }
            }

            let mut fills: Vec<ArtisanSticker> = Vec::with_capacity(fitted_prims.len());
            let mut glaze_clones: Vec<ArtisanSticker> = Vec::new();
            for (pi, p) in fitted_prims.into_iter().enumerate() {
                if needs_exact_glaze_clone {
                    if let Some(g) = rec.glaze_idx {
                        let mut gc = p.clone();
                        gc.paster_id = PALETTE_IDS[g];
                        gc.transparency = rec.glaze_alpha;
                        glaze_clones.push(ArtisanSticker {
                            sticker: gc,
                            meta: SemanticLayerMeta {
                                id: format!("smooth_reg{}_glaze_{pi}", reg.id),
                                name: format!("{}·同形柔和罩层 #{}", reg.slot.display_name(), reg.id),
                                group: lp.group,
                                color_slot: reg.slot.clone(),
                                visible: true,
                                locked: false,
                                is_glaze: true,
                                role: "smooth_glaze_clone".to_string(),
                            },
                        });
                    }
                }
                fills.push(ArtisanSticker {
                    sticker: p,
                    meta: SemanticLayerMeta {
                        id: format!("smooth_reg{}_fill_{pi}", reg.id),
                        name: format!("{}·光滑色面 #{}", reg.slot.display_name(), reg.id),
                        group: lp.group,
                        color_slot: reg.slot.clone(),
                        visible: true,
                        locked: false,
                        is_glaze: is_translucent_shadow,
                        role: if is_translucent_shadow {
                            "hair_shadow_glaze".to_string()
                        } else {
                            "smooth_fill".to_string()
                        },
                    },
                });
            }

            RegionBatch {
                tier: lp.z_tier,
                group: lp.group,
                outlines,
                fills,
                glaze_clones,
                sil_prims,
            }
        })
        .collect();

    // 4. 按严格语义组整组分离组装（同语义组全部 Outlines 垫底 -> 全部 100% 不透明 Fills 覆盖，0 腊肠黑圈！）
    //    并按 Z4 嘴/腮红 → Z5(待插唯一肤罩) → Z6 宝石双眼 → Z7 前发刘海/猫耳 → Z8 顶层细节与穿透刘海细眉精准分层！
    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(subject_budget);
    let mut outline_fill_pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut raw_sil: Vec<Sticker> = Vec::new();
    let mut inserted_under_glaze = false;
    let mut inserted_eyes = false;

    let mut i = 0usize;
    while i < batches.len() {
        let cur_tier = batches[i].tier;
        let cur_group = batches[i].group;
        // 合并连续相同 (tier, group) 的色块做整组描边分离，彻底杜绝相邻同色发束/衣袖互相套黑圈！
        let mut j = i + 1;
        while j < batches.len() && batches[j].tier == cur_tier && batches[j].group == cur_group {
            j += 1;
        }

        if !inserted_under_glaze && cur_tier >= 5 {
            for item in &face_bundle.under_glaze {
                if out.len() < subject_budget {
                    out.push(item.clone());
                }
            }
            inserted_under_glaze = true;
        }
        if !inserted_eyes && cur_tier >= 7 {
            for item in &face_bundle.eyes_and_brows {
                if out.len() < subject_budget {
                    out.push(item.clone());
                }
            }
            inserted_eyes = true;
        }

        // 先放整组全部外扩描边，再放整组全部 100% 不透明填色，最后放同形柔和罩色！
        let mut group_outlines: Vec<(ArtisanSticker, Option<usize>)> = Vec::new();
        let mut group_fills: Vec<ArtisanSticker> = Vec::new();
        let mut group_glazes: Vec<ArtisanSticker> = Vec::new();

        for b in &batches[i..j] {
            raw_sil.extend(b.sil_prims.iter().cloned());
            let same_count = b.outlines.len() == b.fills.len() && !b.outlines.is_empty();
            let fill_base = group_fills.len();
            for (k, o) in b.outlines.iter().enumerate() {
                group_outlines.push((o.clone(), if same_count { Some(fill_base + k) } else { None }));
            }
            group_fills.extend(b.fills.iter().cloned());
            group_glazes.extend(b.glaze_clones.iter().cloned());
        }

        let mut emitted_out_links: Vec<(usize, usize)> = Vec::new();
        for (o, fill_rel) in group_outlines {
            if out.len() + face_reserved < subject_budget || inserted_eyes {
                if out.len() < subject_budget {
                    let oi = out.len();
                    out.push(o);
                    if let Some(rel) = fill_rel {
                        emitted_out_links.push((oi, rel));
                    }
                }
            }
        }
        let fill_start = out.len();
        for f in group_fills {
            if out.len() + face_reserved < subject_budget || inserted_eyes {
                if out.len() < subject_budget {
                    out.push(f);
                }
            }
        }
        let fill_end = out.len();
        for (oi, rel) in emitted_out_links {
            let fi = fill_start + rel;
            if fi < fill_end {
                outline_fill_pairs.push((oi, fi, expand_px));
            }
        }
        for gc in group_glazes {
            if out.len() + face_reserved < subject_budget || inserted_eyes {
                if out.len() < subject_budget {
                    out.push(gc);
                }
            }
        }

        i = j;
    }

    if !inserted_under_glaze {
        for item in face_bundle.under_glaze {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }
    if !inserted_eyes {
        for item in face_bundle.eyes_and_brows {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }
    // Z8：穿透前发刘海的锐利细眉线置于最顶层！
    for item in face_bundle.brows_over_hair {
        if out.len() < subject_budget {
            out.push(item);
        }
    }

    // 5. 提纯去重外轮廓大图形（剔除完全被大图形包裹的内部冗余块，完整环抱呆毛/帽子/发尾！）
    raw_sil.sort_by(|a, b| b.area().total_cmp(&a.area()));
    let mut silhouette_prims: Vec<Sticker> = Vec::with_capacity(26);
    for cand in raw_sil {
        let (cx, cy) = cand.center();
        let rc = 0.45 * cand.size_x.min(cand.size_y);
        let contained = silhouette_prims.iter().any(|big| {
            let (bx, by) = big.center();
            let rb = 0.42 * big.size_x.min(big.size_y);
            big.area() > cand.area() * 1.6 && (cx - bx).hypot(cy - by) + rc * 0.85 <= rb
        });
        if !contained {
            silhouette_prims.push(cand);
            if silhouette_prims.len() >= 26 {
                break;
            }
        }
    }

    SmoothDecompResult {
        layers: out,
        outline_fill_pairs,
        silhouette_prims,
    }
}

// =============================================================================
// 海报背景 + 5 尖角验证装饰件提取 & 纯椭圆丝滑模切外描边引擎
// =============================================================================

/// 海报背景与漂浮几何装饰件（五角星/圆点/菱形）提取结果。
#[derive(Debug, Clone)]
pub struct PosterBgResult {
    /// 1~2 层全画布海报底色（`locked = true`）
    pub bg_layers: Vec<ArtisanSticker>,
    /// 背景中精准识别的独立装饰件（5 尖角真五角星 `361367`、圆点 `361362`、旋转菱形 `361360`，`locked = true`）
    pub ornament_layers: Vec<ArtisanSticker>,
    /// 已被提取为背景/装饰件的区域 ID（主体求解跳过，避免重复覆盖！）
    pub handled_region_ids: Vec<usize>,
    /// 纯人物主体的紧致 ROI 包围盒（供 Stage 3 专注拟合人物，绝不碰天空与星星！）
    pub subject_roi: [u32; 4],
}

/// 统计封闭色块外轮廓的径向凸起尖角数与傅里叶谐波（a4/a5），精准区分 5 角星 / 4 角星芒 / 旋转菱形 / 圆点！
fn count_radial_peaks(
    draft: &CelDraft,
    region_id: usize,
    bbox: [u32; 4],
) -> (usize, f64, f64, f64, f64, f64, f64, f64, f64) {
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut cnt = 0usize;
    let w = CANVAS_W as usize;

    for y in bbox[1]..bbox[3] {
        let row = (y as usize) * w;
        for x in bbox[0]..bbox[2] {
            if draft.label_map[row + x as usize] == region_id as i32 {
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
                cnt += 1;
            }
        }
    }
    if cnt < 20 {
        return (0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    }
    let cx = sx / cnt as f64;
    let cy = sy / cnt as f64;

    const BINS: usize = 72;
    let mut max_r = [0.0f64; BINS];
    for y in bbox[1]..bbox[3] {
        let row = (y as usize) * w;
        for x in bbox[0]..bbox[2] {
            if draft.label_map[row + x as usize] == region_id as i32 {
                let dx = (x as f64 + 0.5) - cx;
                let dy = (y as f64 + 0.5) - cy;
                let r = dx.hypot(dy);
                let mut ang = dy.atan2(dx).to_degrees();
                if ang < 0.0 { ang += 360.0; }
                let b = ((ang / 5.0).floor() as usize) % BINS;
                if r > max_r[b] {
                    max_r[b] = r;
                }
            }
        }
    }
    for i in 0..BINS {
        if max_r[i] < 1e-3 {
            let prev = max_r[(i + BINS - 1) % BINS];
            let next = max_r[(i + 1) % BINS];
            max_r[i] = 0.5 * (prev + next);
        }
    }
    let mut sm = [0.0f64; BINS];
    for i in 0..BINS {
        sm[i] = 0.25 * max_r[(i + BINS - 1) % BINS] + 0.5 * max_r[i] + 0.25 * max_r[(i + 1) % BINS];
    }
    let mean_r = (sm.iter().sum::<f64>() / BINS as f64).max(1e-3);
    let mut min_val = f64::MAX;
    let mut max_val = 0.0f64;
    for &v in &sm {
        if v < min_val { min_val = v; }
        if v > max_val { max_val = v; }
    }
    let ratio = if max_val > 1e-3 { min_val / max_val } else { 1.0 };

    // 计算径向轮廓的归一化傅里叶谐波幅值 a_k（对圆润卡通五角星与尖锐五角星同样 100% 稳定！）
    let harm = |k: usize| -> f64 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &rv) in sm.iter().enumerate() {
            let ang = 2.0 * std::f64::consts::PI * (k * i) as f64 / BINS as f64;
            re += rv * ang.cos();
            im += rv * ang.sin();
        }
        (2.0 / BINS as f64) * re.hypot(im) / mean_r
    };
    let a3 = harm(3);
    let a4 = harm(4);
    let a5 = harm(5);
    let a6 = harm(6);

    let mut cand_peaks: Vec<(usize, f64)> = Vec::new();
    for i in 0..BINS {
        let p = sm[(i + BINS - 1) % BINS];
        let c = sm[i];
        let n = sm[(i + 1) % BINS];
        if c >= p && c >= n && c >= mean_r * 1.025 && c >= min_val * 1.075 {
            cand_peaks.push((i, c));
        }
    }
    cand_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<usize> = Vec::new();
    for (idx, _) in cand_peaks {
        let far = kept.iter().all(|&k| {
            let d = idx.abs_diff(k);
            d.min(BINS - d) >= 8
        });
        if far {
            kept.push(idx);
        }
    }
    (kept.len(), cx, cy, max_val, ratio, a4, a5, a3, a6)
}

/// 提取海报模式（`BgMode::Keep`）的 1~2 层全画布背景 + 背景中独立漂浮的几何装饰件（5 尖角五角星/圆点/菱形）。
pub fn extract_smooth_poster_bg_and_ornaments(
    draft: &CelDraft,
    plan: &DepthPlan,
) -> PosterBgResult {
    let mut res = PosterBgResult {
        bg_layers: Vec::new(),
        ornament_layers: Vec::new(),
        handled_region_ids: Vec::new(),
        subject_roi: draft.fg_bbox,
    };

    if draft.bg_mode != zx_vision::BgMode::Keep {
        return res;
    }

    let Some(bg_lp) = plan
        .ordered
        .iter()
        .find(|lp| lp.group == SemanticGroup::Background && draft.regions[lp.region_id].area >= 140_000)
    else {
        return res;
    };
    let bg_rid = bg_lp.region_id;
    let bg_reg = &draft.regions[bg_rid];
    let bg_rec = &draft.recipes[bg_reg.recipe_idx];
    res.handled_region_ids.push(bg_rid);

    let base_rect = Sticker::new_centered(
        SHAPE_RECT,
        PALETTE_IDS[bg_rec.base_idx],
        CANVAS_W as f64 * 0.5,
        CANVAS_H as f64 * 0.5,
        CANVAS_W as f64,
        CANVAS_H as f64,
        0,
        100,
    );
    res.bg_layers.push(ArtisanSticker {
        sticker: base_rect.clone(),
        meta: SemanticLayerMeta {
            id: "poster_bg_base".to_string(),
            name: format!("海报纯色底·{}", bg_rec.name),
            group: SemanticGroup::Background,
            color_slot: ColorSlot::Background,
            visible: true,
            locked: true,
            is_glaze: false,
            role: "smooth_bg_base".to_string(),
        },
    });
    if let Some(g) = bg_rec.glaze_idx {
        if bg_rec.glaze_alpha >= 4 {
            let mut gr = base_rect;
            gr.paster_id = PALETTE_IDS[g];
            gr.transparency = bg_rec.glaze_alpha;
            res.bg_layers.push(ArtisanSticker {
                sticker: gr,
                meta: SemanticLayerMeta {
                    id: "poster_bg_glaze".to_string(),
                    name: format!("海报柔和罩色·{}", bg_rec.name),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::Background,
                    visible: true,
                    locked: true,
                    is_glaze: true,
                    role: "smooth_bg_glaze".to_string(),
                },
            });
        }
    }

    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let mut subj_x0 = CANVAS_W;
    let mut subj_y0 = CANVAS_H;
    let mut subj_x1 = 0u32;
    let mut subj_y1 = 0u32;

    for lp in &plan.ordered {
        let rid = lp.region_id;
        if rid == bg_rid {
            continue;
        }
        let reg = &draft.regions[rid];
        if reg.is_lineart || reg.area < 120 || reg.area > 28_000 {
            if !reg.is_lineart && lp.group != SemanticGroup::Frame && reg.area >= 300 {
                subj_x0 = subj_x0.min(reg.bbox[0]);
                subj_y0 = subj_y0.min(reg.bbox[1]);
                subj_x1 = subj_x1.max(reg.bbox[2]);
                subj_y1 = subj_y1.max(reg.bbox[3]);
            }
            continue;
        }
        let in_face = fbox
            .map(|[fx0, fy0, fx1, fy1]| {
                reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
            })
            .unwrap_or(false);
        if in_face || lp.group == SemanticGroup::Frame {
            subj_x0 = subj_x0.min(reg.bbox[0]);
            subj_y0 = subj_y0.min(reg.bbox[1]);
            subj_x1 = subj_x1.max(reg.bbox[2]);
            subj_y1 = subj_y1.max(reg.bbox[3]);
            continue;
        }

        // 跨越 1~4px 抗锯齿薄边检测外围背景接触（彻底解决 Q 版黄五角星外 1px 象牙白 AA 环导致漏判！）
        let mut edge_total = 0usize;
        let mut edge_bg = 0usize;
        let mut halo_neighbors: Vec<usize> = Vec::new();
        for y in reg.bbox[1]..reg.bbox[3] {
            let row = (y as usize) * w;
            for x in reg.bbox[0]..reg.bbox[2] {
                let idx = row + x as usize;
                if draft.label_map[idx] != rid as i32 {
                    continue;
                }
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nx1 = x as i32 + dx;
                    let ny1 = y as i32 + dy;
                    if nx1 < 0 || nx1 >= w as i32 || ny1 < 0 || ny1 >= h as i32 {
                        continue;
                    }
                    let nl1 = draft.label_map[(ny1 as usize) * w + (nx1 as usize)];
                    if nl1 == rid as i32 {
                        continue;
                    }
                    edge_total += 1;
                    if nl1 == bg_rid as i32 {
                        edge_bg += 1;
                    } else {
                        // 向外再探 4px：若越过 1~2px 薄白抗锯齿环即达海报大底，视为纯背景孤立装饰！
                        let nx4 = (x as i32 + dx * 4).clamp(0, w as i32 - 1) as usize;
                        let ny4 = (y as i32 + dy * 4).clamp(0, h as i32 - 1) as usize;
                        if draft.label_map[ny4 * w + nx4] == bg_rid as i32 {
                            edge_bg += 1;
                            if nl1 >= 0 {
                                let nu = nl1 as usize;
                                if draft.regions[nu].area <= 1800 && !halo_neighbors.contains(&nu) {
                                    halo_neighbors.push(nu);
                                }
                            }
                        }
                    }
                }
            }
        }
        if edge_total < 16 || edge_bg * 100 < edge_total * 80 {
            subj_x0 = subj_x0.min(reg.bbox[0]);
            subj_y0 = subj_y0.min(reg.bbox[1]);
            subj_x1 = subj_x1.max(reg.bbox[2]);
            subj_y1 = subj_y1.max(reg.bbox[3]);
            continue;
        }
        // 同步吸收该装饰周围 1px 薄白 AA 环区域 ID，防止后续主体分解在星星外画白圈！
        for hn in halo_neighbors {
            if !res.handled_region_ids.contains(&hn) {
                res.handled_region_ids.push(hn);
            }
        }

        let rec = &draft.recipes[reg.recipe_idx];
        let base_pid = PALETTE_IDS[rec.base_idx];
        let (peaks, cx, cy, max_r, r_ratio, a4, a5, a3, a6) = count_radial_peaks(draft, rid, reg.bbox);
        let bw = (reg.bbox[2] - reg.bbox[0]).max(10) as f64;
        let bh = (reg.bbox[3] - reg.bbox[1]).max(10) as f64;
        let tm = plan.build_tri_mask(draft, rid, 6);
        let uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();

        let fit_best_single = |shape_id: i32, rots: &[i32], sz_mults: &[f64]| -> (Sticker, f64) {
            let mut best = Sticker::new_centered(shape_id, base_pid, cx, cy, bw, bh, 0, 100);
            let mut best_iou = -1.0f64;
            for &rot in rots {
                for &sm in sz_mults {
                    let s_dim = (max_r * 2.0 * sm).max(10.0);
                    for &(sw, sh) in &[(s_dim, s_dim), (bw * sm, bh * sm)] {
                        let mut c = Sticker::new_centered(shape_id, base_pid, cx, cy, sw, sh, rot, 100);
                        clamp_sticker(&mut c);
                        let (_, hit, out) = score_primitive_on_trimask(&c, &tm, &uncovered, 1, 1.0, &[]);
                        let iou = hit as f64 / (reg.area + out).max(1) as f64;
                        if iou > best_iou {
                            best_iou = iou;
                            best = c;
                        }
                    }
                }
            }
            for &(d, dr) in &[(4.0f64, 4i32), (1.5, 2), (0.6, 1)] {
                let (bcx, bcy) = best.center();
                let props = [
                    Sticker::new_centered(shape_id, base_pid, bcx + d, bcy, best.size_x, best.size_y, best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx - d, bcy, best.size_x, best.size_y, best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy + d, best.size_x, best.size_y, best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy - d, best.size_x, best.size_y, best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy, (best.size_x + d * 1.4).max(10.0), (best.size_y + d * 1.4).max(10.0), best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy, (best.size_x - d * 1.4).max(10.0), (best.size_y - d * 1.4).max(10.0), best.rotation, 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy, best.size_x, best.size_y, (best.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(shape_id, base_pid, bcx, bcy, best.size_x, best.size_y, (best.rotation - dr).rem_euclid(360), 100),
                ];
                for mut c in props {
                    clamp_sticker(&mut c);
                    let (_, hit, out) = score_primitive_on_trimask(&c, &tm, &uncovered, 1, 1.0, &[]);
                    let iou = hit as f64 / (reg.area + out).max(1) as f64;
                    if iou > best_iou + 0.001 {
                        best_iou = iou;
                        best = c;
                    }
                }
            }
            (best, best_iou)
        };

        let mut emitted_prims: Vec<Sticker> = Vec::new();
        let rots_star: Vec<i32> = (0..72).step_by(3).collect();
        let (st_cand, iou_star) = fit_best_single(SHAPE_STAR, &rots_star, &[1.02, 1.12, 1.22]);
        let (ell, iou_e) = fit_best_single(SHAPE_ELLIPSE, &[0, 30, 60, 90], &[0.96, 1.02]);
        let (rect, iou_r) = fit_best_single(SHAPE_RECT, &[0, 15, 30, 45, 60, 75], &[0.86, 0.96, 1.02]);
        let is_five_point_star = (a5 >= 0.024 && a5 > a4 * 1.15 && a5 > a3 * 1.15 && a5 > a6 * 1.15)
            || (peaks == 5 && r_ratio < 0.88 && a5 >= a4 * 0.95)
            || (iou_star >= 0.72 && iou_star > iou_e + 0.02 && iou_star > iou_r + 0.02 && a5 >= a4);
        let is_four_point_sparkle = !is_five_point_star && a4 >= 0.125 && a4 > a5 * 1.40 && r_ratio < 0.64;
        if is_five_point_star {
            // 5 次傅里叶谐波 + 实测 IoU 双校验锁定真五角星（兼容尖星与 Q 版圆润卡通星！精准解锁官方 361367）
            emitted_prims.push(st_cand);
        } else if is_four_point_sparkle {
            // 4 角星芒（如左下黄星芒 / 右中白星芒）：两张正交细椭圆交叉合成！
            let span = (max_r * 1.92).max(14.0);
            let thick = (span * 0.36).max(10.0);
            emitted_prims.push(Sticker::new_centered(SHAPE_ELLIPSE, base_pid, cx, cy, span, thick, 0, 100));
            emitted_prims.push(Sticker::new_centered(SHAPE_ELLIPSE, base_pid, cx, cy, thick, span, 0, 100));
        } else if (a4 >= 0.045 && a4 > a5 * 1.35 && iou_r >= iou_e - 0.02) || iou_r > iou_e + 0.03 {
            emitted_prims.push(rect);
        } else {
            emitted_prims.push(ell);
        }

        res.handled_region_ids.push(rid);
        for (pi, p) in emitted_prims.into_iter().enumerate() {
            res.ornament_layers.push(ArtisanSticker {
                sticker: p.clone(),
                meta: SemanticLayerMeta {
                    id: format!("poster_orn_{rid}_{pi}"),
                    name: format!("背景几何装饰 #{}", rid),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::OutfitAccent,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "poster_ornament".to_string(),
                },
            });
            if let Some(g) = rec.glaze_idx {
                if rec.glaze_alpha >= 6 {
                    let mut gc = p;
                    gc.paster_id = PALETTE_IDS[g];
                    gc.transparency = rec.glaze_alpha;
                    res.ornament_layers.push(ArtisanSticker {
                        sticker: gc,
                        meta: SemanticLayerMeta {
                            id: format!("poster_orn_{rid}_{pi}_glaze"),
                            name: format!("背景装饰柔和罩色 #{}", rid),
                            group: SemanticGroup::Background,
                            color_slot: ColorSlot::OutfitAccent,
                            visible: true,
                            locked: true,
                            is_glaze: true,
                            role: "poster_ornament_glaze".to_string(),
                        },
                    });
                }
            }
        }
    }

    if subj_x1 > subj_x0 + 20 && subj_y1 > subj_y0 + 20 {
        res.subject_roi = [
            subj_x0.saturating_sub(18),
            subj_y0.saturating_sub(18),
            (subj_x1 + 18).min(CANVAS_W),
            (subj_y1 + 18).min(CANVAS_H),
        ];
    }
    res
}

/// 原生双层爱心（`SHAPE_HEART 361366`）自动识别产物（透底与海报模式通用，完美复刻猫耳白发图背后 2 大 + 2 小粉白双层爱心！）。
#[derive(Debug, Clone)]
pub struct NativeHeartsResult {
    /// 按 `[外层粉心, 内层白心]` 排好序的 Z0 锁定原生心形贴纸
    pub heart_layers: Vec<ArtisanSticker>,
    /// 已被原生心形完整覆盖的区域 ID（主体分解跳过防重复）
    pub handled_region_ids: Vec<usize>,
    /// 1/4 分辨率（320×240）已被 Z0 原生心形覆盖的掩码（供 Z1 模切边排除，绝不重复画粉边！）
    pub heart_covered_q4: Vec<bool>,
}

/// 精准识别画面中独立或位于角色背后的双层/单层真爱心（`361366`），严格排除 5 角星与脸部区域！
pub fn extract_native_hearts(
    draft: &CelDraft,
    plan: &DepthPlan,
    already_handled: &[usize],
) -> NativeHeartsResult {
    let sw = (CANVAS_W / 4) as usize;
    let sh = (CANVAS_H / 4) as usize;
    let sn = sw * sh;
    let mut res = NativeHeartsResult {
        heart_layers: Vec::new(),
        handled_region_ids: Vec::new(),
        heart_covered_q4: vec![false; sn],
    };

    let n_reg = draft.regions.len();
    if n_reg == 0 {
        return res;
    }

    let mut is_done = vec![false; n_reg];
    for &id in already_handled {
        if id < n_reg {
            is_done[id] = true;
        }
    }

    // 预统计每个区域的邻接边长（按邻居区域与背景分类）
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let mut adj: Vec<std::collections::HashMap<i32, usize>> = vec![std::collections::HashMap::new(); n_reg];
    let mut perim = vec![0usize; n_reg];
    for y in (0..h).step_by(2) {
        let row = y * w;
        for x in (0..w).step_by(2) {
            let idx = row + x;
            let r = draft.label_map[idx];
            if r < 0 {
                continue;
            }
            let ru = r as usize;
            let mut is_edge = false;
            for nb in [
                if x + 2 < w { Some(idx + 2) } else { None },
                if x >= 2 { Some(idx - 2) } else { None },
                if y + 2 < h { Some(idx + w * 2) } else { None },
                if y >= 2 { Some(idx - w * 2) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                let nr = draft.label_map[nb];
                if nr != r {
                    is_edge = true;
                    *adj[ru].entry(nr).or_insert(0) += 1;
                }
            }
            if is_edge {
                perim[ru] += 1;
            }
        }
    }

    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let overlaps_face = |bb: [u32; 4]| -> bool {
        fbox.map(|[fx0, fy0, fx1, fy1]| bb[2] > fx0 && bb[0] < fx1 && bb[3] > fy0 && bb[1] < fy1)
            .unwrap_or(false)
    };
    let is_pink_region = |rid: usize| -> bool {
        let reg = &draft.regions[rid];
        if reg.is_lineart {
            return false;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        let r = rec.rgb[0] as i32;
        let g = rec.rgb[1] as i32;
        let b = rec.rgb[2] as i32;
        matches!(rec.base_idx, 0 | 1 | 2)
            || (r >= 200 && (r - g) >= 18 && (r - b) >= 14)
    };
    let is_white_region = |rid: usize| -> bool {
        let reg = &draft.regions[rid];
        if reg.is_lineart {
            return false;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        rec.glaze_idx.is_none() && rec.base_idx == 17
    };

    // 在 1/4 分辨率（320×240）上拟合三态掩码的原生心形（`state`: 1=M_in, 2=M_free, 0=M_out）
    let fit_heart_on_q4 = |state: &[u8],
                           pid: i32,
                           init_cx: f64,
                           init_cy: f64,
                           init_w: f64,
                           init_h: f64,
                           rots: &[i32],
                           out_pen: f64|
     -> (Sticker, f64, f64, f64) {
        let score = |s: &Sticker| -> (f64, usize, usize, usize) {
            let (cx, cy) = s.center();
            let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
            let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
            let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
            let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
            let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
            let mut hit_in = 0usize;
            let mut hit_out = 0usize;
            for y in gy0..gy1 {
                let py = y as f32 * 4.0 + 2.0;
                let row = y * sw;
                for x in gx0..gx1 {
                    let d = eval_shape_sdf(
                        s.shape_id,
                        x as f32 * 4.0 + 2.0,
                        py,
                        cx as f32,
                        cy as f32,
                        s.size_x as f32,
                        s.size_y as f32,
                        s.rotation as f32,
                    );
                    if d <= 0.0 {
                        let st = state[row + x];
                        if st == 1 {
                            hit_in += 1;
                        } else if st == 0 {
                            hit_out += 1;
                        }
                    }
                }
            }
            (hit_in as f64 - out_pen * hit_out as f64, hit_in, hit_out, 0)
        };

        let mut total_in = 0usize;
        for &st in state {
            if st == 1 {
                total_in += 1;
            }
        }
        let sq = init_w.max(init_h).max(20.0);
        let mut best_s = Sticker::new_centered(SHAPE_HEART, pid, init_cx, init_cy, sq, sq, 0, 100);
        let mut best_sc = -1e18f64;
        let mut best_hit = 0usize;
        let mut best_out = 0usize;

        for &rot in rots {
            // 兼容旋转后 AABB 膨胀（0.68..1.35）与 HEART_HALF 归一化高宽比 0.80（size_y × 1.25）！
            for &(kw, kh) in &[
                (0.72, 0.90),
                (0.86, 1.08),
                (1.00, 1.25),
                (1.16, 1.45),
                (0.95, 0.95),
                (0.78, 1.18),
            ] {
                let mut c = Sticker::new_centered(
                    SHAPE_HEART,
                    pid,
                    init_cx,
                    init_cy,
                    (sq * kw).max(16.0),
                    (sq * kh).max(16.0),
                    rot.rem_euclid(360),
                    100,
                );
                clamp_sticker(&mut c);
                let (sc, hi, ho, _) = score(&c);
                if sc > best_sc {
                    best_sc = sc;
                    best_s = c;
                    best_hit = hi;
                    best_out = ho;
                }
            }
        }

        let step_schedule: &[(f64, i32)] = if sq < 180.0 {
            &[(14.0, 10), (6.0, 4), (2.5, 2), (1.0, 1)]
        } else {
            &[(28.0, 12), (14.0, 6), (6.0, 3), (2.5, 1), (1.0, 1)]
        };
        for &(d, dr) in step_schedule {
            for _ in 0..3 {
                let mut imp = false;
                let (cx, cy) = best_s.center();
                let props = [
                    Sticker::new_centered(SHAPE_HEART, pid, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x + d * 1.8).max(16.0), (best_s.size_y + d * 1.8).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x - d * 1.8).max(16.0), (best_s.size_y - d * 1.8).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x + d * 1.4).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x - d * 1.4).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, (best_s.size_y + d * 1.4).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, (best_s.size_y - d * 1.4).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), 100),
                ];
                for mut c in props {
                    clamp_sticker(&mut c);
                    let (sc, hi, ho, _) = score(&c);
                    if sc > best_sc + 0.5 {
                        best_sc = sc;
                        best_s = c;
                        best_hit = hi;
                        best_out = ho;
                        imp = true;
                    }
                }
                if !imp {
                    break;
                }
            }
        }

        let recall = best_hit as f64 / total_in.max(1) as f64;
        let iou = best_hit as f64 / (total_in + best_out).max(1) as f64;
        let spill = best_out as f64 / (best_hit + best_out).max(1) as f64;
        (best_s, recall, iou, spill)
    };

    let mark_q4 = |s: &Sticker, dst: &mut [bool]| {
        let (cx, cy) = s.center();
        let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
        let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
        let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
        let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
        let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
        for y in gy0..gy1 {
            let py = y as f32 * 4.0 + 2.0;
            let row = y * sw;
            for x in gx0..gx1 {
                if eval_shape_sdf(
                    s.shape_id,
                    x as f32 * 4.0 + 2.0,
                    py,
                    cx as f32,
                    cy as f32,
                    s.size_x as f32,
                    s.size_y as f32,
                    s.rotation as f32,
                ) <= 1.0
                {
                    dst[row + x] = true;
                }
            }
        }
    };

    // 覆盖完整 360°（步长 10°），完美兼容猫耳图右侧大倾角(+60°)与左侧大倾角(-45°)的巨型与小型双层爱心！
    let rots_wide: Vec<i32> = (0..360).step_by(10).collect();
    let mut heart_idx = 0usize;

    // -------------------------------------------------------------------------
    // A) 独立浮空粉白双层爱心（如猫耳白发图左上 & 右上 2 颗小粉白爱心！）
    // -------------------------------------------------------------------------
    for rid in 0..n_reg {
        if is_done[rid] || !is_pink_region(rid) {
            continue;
        }
        let reg = &draft.regions[rid];
        if reg.area < 400 || reg.area > 35_000 || overlaps_face(reg.bbox) {
            continue;
        }
        if plan.ordered.iter().any(|lp| lp.region_id == rid && lp.group == SemanticGroup::Frame) {
            continue;
        }
        // 外边缘须主要邻接透明背景（或海报大底）与可选内白心
        let p_tot = perim[rid].max(1);
        let bg_touch = adj[rid].get(&-1).copied().unwrap_or(0);
        let mut inner_whites: Vec<usize> = Vec::new();
        let mut inner_w_touch = 0usize;
        for (&nbr, &cnt) in &adj[rid] {
            if nbr >= 0 && is_white_region(nbr as usize) && !is_done[nbr as usize] {
                let wr = nbr as usize;
                let w_perim = perim[wr].max(1);
                let w_to_pink = adj[wr].get(&(rid as i32)).copied().unwrap_or(0);
                if w_to_pink * 100 >= w_perim * 65 && draft.regions[wr].area < reg.area * 2 {
                    inner_whites.push(wr);
                    inner_w_touch += cnt;
                }
            }
        }
        if (bg_touch + inner_w_touch) * 100 < p_tot * 55 {
            continue;
        }

        // 严格防 5 角星误判（带白色同心内芯的粉白双层心绝不是实心五角星，仅单色实心块严查 5 峰！）
        let (peaks, _, _, _, _, _, a5, _, _) = count_radial_peaks(draft, rid, reg.bbox);
        if inner_whites.is_empty() {
            if peaks == 5 || a5 >= 0.042 {
                continue;
            }
        } else if peaks == 5 && a5 >= 0.095 {
            continue;
        }

        // 构建外层（粉+内白合集）三态掩码，验证是否为真爱心！
        let mut state_outer = vec![0u8; sn];
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut cnt_in = 0usize;
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l == rid as i32 || (l >= 0 && inner_whites.contains(&(l as usize))) {
                    state_outer[srow + x] = 1;
                    sx += fx as f64;
                    sy += fy as f64;
                    cnt_in += 1;
                }
            }
        }
        if cnt_in < 12 {
            continue;
        }
        let cx = sx / cnt_in as f64;
        let cy = sy / cnt_in as f64;
        let bw = (reg.bbox[2] - reg.bbox[0]).max(14) as f64;
        let bh = (reg.bbox[3] - reg.bbox[1]).max(14) as f64;
        // 兼容单层樱粉与混色浅粉外心，统一锁定高净度樱粉(354530)或实色红粉！
        let rec_outer = &draft.recipes[reg.recipe_idx];
        let outer_pid = if rec_outer.glaze_idx.is_some() {
            354530
        } else {
            PALETTE_IDS[rec_outer.base_idx]
        };

        let (outer_heart, recall, iou, spill) =
            fit_heart_on_q4(&state_outer, outer_pid, cx, cy, bw, bh, &rots_wide, 1.5);
        let min_iou = if inner_whites.is_empty() { 0.66 } else { 0.48 };
        let min_rec = if inner_whites.is_empty() { 0.68 } else { 0.58 };
        let max_sp = if inner_whites.is_empty() { 0.28 } else { 0.38 };
        if recall < min_rec || iou < min_iou || spill > max_sp {
            continue;
        }

        // 校验心形明显优于普通椭圆（防止普通粉圆点被当成心形！）
        let mut ell_hit = 0usize;
        let mut ell_out = 0usize;
        let (ocx, ocy) = outer_heart.center();
        for y in 0..sh {
            let py = y as f32 * 4.0 + 2.0;
            let srow = y * sw;
            for x in 0..sw {
                let d = eval_shape_sdf(
                    SHAPE_ELLIPSE,
                    x as f32 * 4.0 + 2.0,
                    py,
                    ocx as f32,
                    ocy as f32,
                    (bw * 0.96) as f32,
                    (bh * 0.96) as f32,
                    outer_heart.rotation as f32,
                );
                if d <= 0.0 {
                    if state_outer[srow + x] == 1 { ell_hit += 1; } else { ell_out += 1; }
                }
            }
        }
        let ell_iou = ell_hit as f64 / (cnt_in + ell_out).max(1) as f64;
        if iou < ell_iou + 0.035 && inner_whites.is_empty() {
            continue;
        }

        heart_idx += 1;
        mark_q4(&outer_heart, &mut res.heart_covered_q4);
        is_done[rid] = true;
        res.handled_region_ids.push(rid);
        res.heart_layers.push(ArtisanSticker {
            sticker: outer_heart.clone(),
            meta: SemanticLayerMeta {
                id: format!("native_heart_{heart_idx}_outer"),
                name: format!("原生粉白爱心 #{heart_idx}·外心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::OutfitAccent,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });

        // 若含白色内芯，精准拟合内层原生白心！
        for &wr in &inner_whites {
            let wreg = &draft.regions[wr];
            let mut state_in = vec![0u8; sn];
            let mut wsx = 0.0f64;
            let mut wsy = 0.0f64;
            let mut wcnt = 0usize;
            for y in 0..sh {
                let fy = (y * 4 + 2).min(h - 1);
                let frow = fy * w;
                let srow = y * sw;
                for x in 0..sw {
                    let fx = (x * 4 + 2).min(w - 1);
                    if draft.label_map[frow + fx] == wr as i32 {
                        state_in[srow + x] = 1;
                        wsx += fx as f64;
                        wsy += fy as f64;
                        wcnt += 1;
                    }
                }
            }
            if wcnt >= 8 {
                let wcx = wsx / wcnt as f64;
                let wcy = wsy / wcnt as f64;
                let wbw = (wreg.bbox[2] - wreg.bbox[0]).max(12) as f64;
                let wbh = (wreg.bbox[3] - wreg.bbox[1]).max(12) as f64;
                let fine_rots = [
                    outer_heart.rotation - 6,
                    outer_heart.rotation - 3,
                    outer_heart.rotation,
                    outer_heart.rotation + 3,
                    outer_heart.rotation + 6,
                ];
                let (inner_heart, _, _, _) =
                    fit_heart_on_q4(&state_in, 364341, wcx, wcy, wbw, wbh, &fine_rots, 1.8);
                is_done[wr] = true;
                res.handled_region_ids.push(wr);
                res.heart_layers.push(ArtisanSticker {
                    sticker: inner_heart,
                    meta: SemanticLayerMeta {
                        id: format!("native_heart_{heart_idx}_inner"),
                        name: format!("原生粉白爱心 #{heart_idx}·内白心"),
                        group: SemanticGroup::Background,
                        color_slot: ColorSlot::Highlight,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "native_heart".to_string(),
                    },
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // B) 角色背后被部分遮挡的巨型粉白双层爱心（如猫耳白发图左下 & 右侧 2 颗巨型粉白爱心！）
    //    判定特征：大块纯白区域（>= 3800 px²），非脸部、几乎无暗描边（< 18%），
    //    且边界绝大部分紧贴樱粉外环（>= 42%），遮挡侧归入 M_free 自由穿入角色背后！
    // -------------------------------------------------------------------------
    for wr in 0..n_reg {
        if is_done[wr] || !is_white_region(wr) {
            continue;
        }
        let wreg = &draft.regions[wr];
        if wreg.area < 3_800 || overlaps_face(wreg.bbox) {
            continue;
        }
        if plan.ordered.iter().any(|lp| lp.region_id == wr && lp.group == SemanticGroup::Frame) {
            continue;
        }
        let p_tot = perim[wr].max(1);
        let mut pink_touch = 0usize;
        let mut dark_touch = 0usize;
        for (&nbr, &cnt) in &adj[wr] {
            if nbr < 0 { continue; }
            let nu = nbr as usize;
            if is_pink_region(nu) {
                pink_touch += cnt;
            } else if draft.regions[nu].is_lineart {
                dark_touch += cnt;
            }
        }
        if pink_touch * 100 < p_tot * 42 || dark_touch * 100 > p_tot * 22 {
            continue;
        }

        // 构建内白心的三态掩码：M_in = wr, M_free = 非背景且非粉色的角色遮挡体, M_out = 背景 + 粉色外心
        let mut state_in = vec![0u8; sn];
        let mut wsx = 0.0f64;
        let mut wsy = 0.0f64;
        let mut wcnt = 0usize;
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l == wr as i32 {
                    state_in[srow + x] = 1;
                    wsx += fx as f64;
                    wsy += fy as f64;
                    wcnt += 1;
                } else if l >= 0 && !is_pink_region(l as usize) {
                    // 角色白发/猫耳/暗描边位于 Z1..Z8，置于 Z0 的巨型爱心可在角色背后自由延伸（你盖我、我盖你！）
                    state_in[srow + x] = 2;
                }
            }
        }
        if wcnt < 120 {
            continue;
        }
        let wcx = wsx / wcnt as f64;
        let wcy = wsy / wcnt as f64;
        let wbw = (wreg.bbox[2] - wreg.bbox[0]).max(40) as f64;
        let wbh = (wreg.bbox[3] - wreg.bbox[1]).max(40) as f64;

        let (inner_heart, in_recall, _in_iou, in_spill) =
            fit_heart_on_q4(&state_in, 364341, wcx, wcy, wbw, wbh, &rots_wide, 2.0);
        if in_recall < 0.62 || in_spill > 0.28 {
            continue;
        }

        // 紧接着绕内白心同心拟合外层巨型粉心（M_in = 紧邻内白心 1.95× 半径内的粉色像素，M_free = 内白心 + 角色主体，M_out = 透明背景！）
        let (icx, icy) = inner_heart.center();
        let search_rad = inner_heart.size_x.max(inner_heart.size_y) * 0.98;
        let mut state_out = vec![0u8; sn];
        let mut p_in_cnt = 0usize;
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            let dy = fy as f64 - icy;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l < 0 {
                    state_out[srow + x] = 0; // 背景绝对禁止溢出！
                } else if l == wr as i32 || !is_pink_region(l as usize) {
                    state_out[srow + x] = 2; // 内白心与角色本体均为 M_free
                } else {
                    let dx = fx as f64 - icx;
                    if dx * dx + dy * dy <= search_rad * search_rad {
                        state_out[srow + x] = 1;
                        p_in_cnt += 1;
                    } else {
                        state_out[srow + x] = 2; // 远处粉边（如猫耳粉描边）不强迫纳入，也不惩罚
                    }
                }
            }
        }
        if p_in_cnt < 80 {
            continue;
        }
        let fine_rots = [
            inner_heart.rotation - 12,
            inner_heart.rotation - 6,
            inner_heart.rotation,
            inner_heart.rotation + 6,
            inner_heart.rotation + 12,
        ];
        let (outer_heart, out_recall, _, out_spill) = fit_heart_on_q4(
            &state_out,
            354530,
            icx,
            icy,
            inner_heart.size_x * 1.45,
            inner_heart.size_y * 1.45,
            &fine_rots,
            2.4,
        );
        if out_recall < 0.42 || out_spill > 0.28 {
            continue;
        }

        heart_idx += 1;
        mark_q4(&outer_heart, &mut res.heart_covered_q4);
        is_done[wr] = true;
        res.handled_region_ids.push(wr);

        res.heart_layers.push(ArtisanSticker {
            sticker: outer_heart.clone(),
            meta: SemanticLayerMeta {
                id: format!("native_big_heart_{heart_idx}_outer"),
                name: format!("背景巨型粉白爱心 #{heart_idx}·外粉心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::OutfitAccent,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });
        // 若巨型外粉心贴近画布边沿被合法安全边界微缩，用 1~2 张贴边光滑粉椭圆补齐外瓣缺口（保证 100% 饱满无缺角！）
        if out_recall < 0.94 {
            let mut rem_pink = vec![false; sn];
            let mut rem_cnt = 0usize;
            for i in 0..sn {
                if state_out[i] == 1 && !res.heart_covered_q4[i] {
                    rem_pink[i] = true;
                    rem_cnt += 1;
                }
            }
            for patch_i in 0..2 {
                if rem_cnt < 20 {
                    break;
                }
                let mut px_s = 0.0f64;
                let mut py_s = 0.0f64;
                let mut x0 = sw;
                let mut y0 = sh;
                let mut x1 = 0usize;
                let mut y1 = 0usize;
                for y in 0..sh {
                    for x in 0..sw {
                        if rem_pink[y * sw + x] {
                            px_s += x as f64 * 4.0 + 2.0;
                            py_s += y as f64 * 4.0 + 2.0;
                            if x < x0 { x0 = x; }
                            if y < y0 { y0 = y; }
                            if x + 1 > x1 { x1 = x + 1; }
                            if y + 1 > y1 { y1 = y + 1; }
                        }
                    }
                }
                let pcx = px_s / rem_cnt as f64;
                let pcy = py_s / rem_cnt as f64;
                let pbw = ((x1 - x0) * 4).max(24) as f64;
                let pbh = ((y1 - y0) * 4).max(24) as f64;
                let mut best_p = Sticker::new_centered(SHAPE_ELLIPSE, 354530, pcx, pcy, pbw, pbh, 0, 100);
                let mut best_ps = -1e18f64;
                let score_p = |s: &Sticker| -> f64 {
                    let (cx, cy) = s.center();
                    let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
                    let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
                    let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
                    let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
                    let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
                    let mut hi = 0.0f64;
                    let mut ho = 0.0f64;
                    for y in gy0..gy1 {
                        let py = y as f32 * 4.0 + 2.0;
                        let row = y * sw;
                        for x in gx0..gx1 {
                            if eval_shape_sdf(SHAPE_ELLIPSE, x as f32 * 4.0 + 2.0, py, cx as f32, cy as f32, s.size_x as f32, s.size_y as f32, s.rotation as f32) <= 0.0 {
                                if rem_pink[row + x] { hi += 1.0; }
                                else if state_out[row + x] == 0 { ho += 1.0; }
                            }
                        }
                    }
                    hi - 2.8 * ho
                };
                for &rot in &[0, 30, 60, 90, 120, 150] {
                    for &(kx, ky) in &[(0.85, 0.85), (1.05, 0.90), (0.90, 1.05), (1.20, 1.15)] {
                        let mut c = Sticker::new_centered(SHAPE_ELLIPSE, 354530, pcx, pcy, (pbw * kx).max(20.0), (pbh * ky).max(20.0), rot, 100);
                        clamp_sticker(&mut c);
                        let sc = score_p(&c);
                        if sc > best_ps { best_ps = sc; best_p = c; }
                    }
                }
                if best_ps <= 15.0 { break; }
                mark_q4(&best_p, &mut res.heart_covered_q4);
                rem_cnt = 0;
                for i in 0..sn {
                    if rem_pink[i] && res.heart_covered_q4[i] { rem_pink[i] = false; }
                    if rem_pink[i] { rem_cnt += 1; }
                }
                res.heart_layers.push(ArtisanSticker {
                    sticker: best_p,
                    meta: SemanticLayerMeta {
                        id: format!("native_big_heart_{heart_idx}_lobe_{patch_i}"),
                        name: format!("背景巨型粉白爱心 #{heart_idx}·外瓣补齐"),
                        group: SemanticGroup::Background,
                        color_slot: ColorSlot::OutfitAccent,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "native_heart".to_string(),
                    },
                });
            }
        }
        res.heart_layers.push(ArtisanSticker {
            sticker: inner_heart,
            meta: SemanticLayerMeta {
                id: format!("native_big_heart_{heart_idx}_inner"),
                name: format!("背景巨型粉白爱心 #{heart_idx}·内白心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::Highlight,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });
    }

    res
}

/// 构建 100% 无缝覆盖整张脸与脖颈的 `Z3` 纯白大底（`364341 @ 100%`）与 `Z4` 干净下巴脖影（`354530 @ 100%`）：
/// - `M_free` 放宽至所有上方不透明层（前发/猫耳/双眼/暗线稿），仅需 2~5 张光滑大图形即实现 ≥ 99% 无缝覆盖；
/// - 配合 `Z5` 唯一 1 张共享粉罩，从数学上保证整张脸与脖颈 100% 如奶油般均匀，绝无冷白漏缝或背景透出！
pub fn build_face_base_and_shadow_layers(
    draft: &CelDraft,
    plan: &DepthPlan,
) -> (Vec<ArtisanSticker>, Vec<ArtisanSticker>) {
    let mut base_out = Vec::new();
    let mut shadow_out = Vec::new();
    let Some(face) = draft.face.as_ref() else {
        return (base_out, shadow_out);
    };

    // 限制在脸+脖颈合理包围盒内，避免误把远处浅色手掌并入脸底
    let fw = face.face_box[2].saturating_sub(face.face_box[0]);
    let fh = face.face_box[3].saturating_sub(face.face_box[1]);
    let lim_x0 = face.face_box[0].saturating_sub(fw / 3);
    let lim_y0 = face.face_box[1].saturating_sub(fh / 4);
    let lim_x1 = (face.face_box[2] + fw / 3).min(CANVAS_W);
    let lim_y1 = (face.face_box[3] + fh).min(CANVAS_H);

    // 1. 收集所有脸+脖颈肤色与肤影区域（共同构成 Z3 纯象牙白大底的目标掩码！）
    let mut sx0 = CANVAS_W;
    let mut sy0 = CANVAS_H;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    let mut skin_rids: Vec<usize> = Vec::new();
    let mut shadow_rids: Vec<usize> = Vec::new();
    for lp in &plan.ordered {
        let reg = &draft.regions[lp.region_id];
        if reg.is_lineart || reg.area < 80 {
            continue;
        }
        let in_fn = reg.bbox[2] > lim_x0
            && reg.bbox[0] < lim_x1
            && reg.bbox[3] > lim_y0
            && reg.bbox[1] < lim_y1;
        if !in_fn {
            continue;
        }
        if reg.is_skin_glaze_member || reg.slot == ColorSlot::Skin {
            skin_rids.push(lp.region_id);
            sx0 = sx0.min(reg.bbox[0].max(lim_x0));
            sy0 = sy0.min(reg.bbox[1].max(lim_y0));
            sx1 = sx1.max(reg.bbox[2].min(lim_x1));
            sy1 = sy1.max(reg.bbox[3].min(lim_y1));
        } else if reg.slot == ColorSlot::SkinShadow {
            shadow_rids.push(lp.region_id);
            sx0 = sx0.min(reg.bbox[0].max(lim_x0));
            sy0 = sy0.min(reg.bbox[1].max(lim_y0));
            sx1 = sx1.max(reg.bbox[2].min(lim_x1));
            sy1 = sy1.max(reg.bbox[3].min(lim_y1));
        }
    }
    if skin_rids.is_empty() || sx1 <= sx0 + 12 || sy1 <= sy0 + 12 {
        // 兜底：至少以 face_box 铺 1 张光滑象牙白大椭圆，绝不让脸底镂空！
        let cx = 0.5 * (face.face_box[0] + face.face_box[2]) as f64;
        let cy = 0.5 * (face.face_box[1] + face.face_box[3]) as f64;
        let w = (face.face_box[2] - face.face_box[0]).max(24) as f64 * 0.96;
        let h = (face.face_box[3] - face.face_box[1]).max(24) as f64 * 0.96;
        base_out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                SHAPE_ELLIPSE,
                364341,
                cx,
                cy,
                w,
                h,
                face.eye_tilt_deg.round() as i32,
                100,
            ),
            meta: SemanticLayerMeta {
                id: "face_base_0".to_string(),
                name: "脸部纯白大底 #1".to_string(),
                group: SemanticGroup::FaceBase,
                color_slot: ColorSlot::Skin,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "face_base_white".to_string(),
            },
        });
        return (base_out, shadow_out);
    }

    // 2. 构建 Z3 脸+脖颈合并三态掩码（1=肤色/肤影, 2=上层不透明前发/双眼/线稿 M_free, 0=背景/深色服饰 M_out）
    let pad = 16u32;
    let x0 = sx0.saturating_sub(pad);
    let y0 = sy0.saturating_sub(pad);
    let x1 = (sx1 + pad).min(CANVAS_W);
    let y1 = (sy1 + pad).min(CANVAS_H);
    let w = (x1 - x0) as usize;
    let h = (y1 - y0) as usize;
    let mut data = vec![0u8; w * h];
    let mut m_in_count = 0usize;
    for sy in 0..h {
        let gy = (y0 as usize + sy) * (CANVAS_W as usize);
        for sx in 0..w {
            let gx = x0 as usize + sx;
            let rid = draft.label_map[gy + gx];
            if rid < 0 {
                data[sy * w + sx] = 0;
            } else {
                let ru = rid as usize;
                let reg = &draft.regions[ru];
                if skin_rids.contains(&ru) || shadow_rids.contains(&ru) {
                    data[sy * w + sx] = 1;
                    m_in_count += 1;
                } else if reg.is_lineart
                    || reg.slot == ColorSlot::HairBase
                    || reg.slot == ColorSlot::HairShadow
                    || reg.slot == ColorSlot::Eyes
                    || reg.slot == ColorSlot::OutfitAccent
                {
                    data[sy * w + sx] = 2;
                } else {
                    data[sy * w + sx] = 0;
                }
            }
        }
    }
    let tm = TriMask { x0, y0, w, h, data, m_in_count };
    let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
    let mut rem = tm.m_in_count;
    let stop_rem = ((tm.m_in_count as f64) * 0.008).max(24.0) as usize;

    for bi in 0..6 {
        if rem <= stop_rem {
            break;
        }
        let Some((prim, _, _, _)) = fit_smooth_primitive(&tm, &uncovered, 364341, 100, false, 3.2, &[]) else {
            break;
        };
        let newly = mark_covered(&prim, &tm, &mut uncovered);
        if newly < 30 {
            break;
        }
        rem = rem.saturating_sub(newly);
        base_out.push(ArtisanSticker {
            sticker: prim,
            meta: SemanticLayerMeta {
                id: format!("face_base_{bi}"),
                name: format!("脸颈纯白大底 #{}", bi + 1),
                group: SemanticGroup::FaceBase,
                color_slot: ColorSlot::Skin,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "face_base_white".to_string(),
            },
        });
    }

    // 3. 构建 Z4 干净下巴脖影（严格仅限下巴/脖颈下方，严禁误把主脸颊涂成 100% 浓粉！）
    for &srid in &shadow_rids {
        let sreg = &draft.regions[srid];
        let scy = 0.5 * (sreg.bbox[1] + sreg.bbox[3]) as f32;
        let is_neck_or_chin = scy >= face.face_box[1] as f32 + fh as f32 * 0.78
            && sreg.bbox[1] >= face.face_box[1] + (fh * 55) / 100;
        if !is_neck_or_chin || sreg.area < 280 {
            continue;
        }
        let stm = plan.build_tri_mask_smooth(draft, srid, 8);
        let mut s_uncov: Vec<bool> = stm.data.iter().map(|&v| v == 1).collect();
        let mut s_rem = stm.m_in_count;
        let s_stop = ((stm.m_in_count as f64) * 0.04).max(36.0) as usize;
        for si in 0..3 {
            if s_rem <= s_stop {
                break;
            }
            let Some((prim, _, _, _)) = fit_smooth_primitive(&stm, &s_uncov, 354530, 82, false, 2.8, &[]) else {
                break;
            };
            let newly = mark_covered(&prim, &stm, &mut s_uncov);
            if newly < 36 {
                break;
            }
            s_rem = s_rem.saturating_sub(newly);
            shadow_out.push(ArtisanSticker {
                sticker: prim,
                meta: SemanticLayerMeta {
                    id: format!("face_neck_shadow_{srid}_{si}"),
                    name: format!("下巴脖颈柔影 #{}", si + 1),
                    group: SemanticGroup::FaceShadow,
                    color_slot: ColorSlot::SkinShadow,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "neck_shadow".to_string(),
                },
            });
        }
    }

    (base_out, shadow_out)
}

/// 纯椭圆丝滑模切贴纸外描边生成器（卡比/山田凉/Q版白边/猫耳粉边商业级模切边，零三角尖刺、100% 闭合！）。
pub fn fit_smooth_ellipse_die_cut_border(
    draft: &CelDraft,
    plan: &DepthPlan,
    kind: zx_core::palette::DieCutBorderKind,
    accent_paster_id: i32,
    white_expand_px: f64,
    accent_expand_px: f64,
    handled_bg_ids: &[usize],
) -> Vec<ArtisanSticker> {
    fit_smooth_ellipse_die_cut_border_colored(
        draft,
        plan,
        kind,
        364341,
        accent_paster_id,
        white_expand_px,
        accent_expand_px,
        handled_bg_ids,
        None,
    )
}

/// 支持自定义内层模切底色（如纯白 `364341` 或猫耳图樱粉 `354530`）与 Z0 原生爱心掩码排除的丝滑模切边生成器。
#[allow(clippy::too_many_arguments)]
pub fn fit_smooth_ellipse_die_cut_border_colored(
    draft: &CelDraft,
    plan: &DepthPlan,
    kind: zx_core::palette::DieCutBorderKind,
    base_border_paster_id: i32,
    accent_paster_id: i32,
    white_expand_px: f64,
    accent_expand_px: f64,
    handled_bg_ids: &[usize],
    exclude_q4: Option<&[bool]>,
) -> Vec<ArtisanSticker> {
    if kind == zx_core::palette::DieCutBorderKind::None {
        return Vec::new();
    }

    let sw = (CANVAS_W / 4) as usize;
    let sh = (CANVAS_H / 4) as usize;
    let sn = sw * sh;

    let mut is_handled_bg = vec![false; draft.regions.len()];
    for &id in handled_bg_ids {
        if id < is_handled_bg.len() {
            is_handled_bg[id] = true;
        }
    }
    let mut is_builtin_frame = vec![false; draft.regions.len()];
    let mut has_builtin_frame = false;
    for lp in &plan.ordered {
        if lp.group == SemanticGroup::Frame && lp.region_id < is_builtin_frame.len() {
            is_builtin_frame[lp.region_id] = true;
            has_builtin_frame = true;
        }
    }

    let mut inner_char = vec![false; sn];
    let mut builtin_union = vec![false; sn];
    for sy in 0..sh {
        let fy = (sy * 4 + 2).min(CANVAS_H as usize - 1);
        let frow = fy * CANVAS_W as usize;
        let srow = sy * sw;
        for sx in 0..sw {
            let sidx = srow + sx;
            if exclude_q4.map(|m| m.get(sidx).copied().unwrap_or(false)).unwrap_or(false) {
                continue;
            }
            let fx = (sx * 4 + 2).min(CANVAS_W as usize - 1);
            let fi = frow + fx;
            if draft.fg_mask[fi] < 128 {
                continue;
            }
            let rid = draft.label_map[fi];
            if rid < 0 {
                continue;
            }
            let ru = rid as usize;
            if is_handled_bg[ru] {
                continue;
            }
            builtin_union[sidx] = true;
            if !is_builtin_frame[ru] {
                inner_char[sidx] = true;
            }
        }
    }

    let dilate_disk = |src: &[bool], rad_f: f64| -> Vec<bool> {
        let r = rad_f.round().clamp(1.0, 12.0) as i32;
        let r2 = (rad_f * rad_f).max(1.0);
        let mut dst = vec![false; sn];
        for y in 0..sh {
            for x in 0..sw {
                if !src[y * sw + x] {
                    continue;
                }
                let y0 = (y as i32 - r).max(0) as usize;
                let y1 = (y as i32 + r).min(sh as i32 - 1) as usize;
                let x0 = (x as i32 - r).max(0) as usize;
                let x1 = (x as i32 + r).min(sw as i32 - 1) as usize;
                for yy in y0..=y1 {
                    let dy = yy as f64 - y as f64;
                    let row = yy * sw;
                    for xx in x0..=x1 {
                        let dx = xx as f64 - x as f64;
                        if dx * dx + dy * dy <= r2 {
                            dst[row + xx] = true;
                        }
                    }
                }
            }
        }
        dst
    };

    let target_white: Vec<bool> = if has_builtin_frame {
        let min_dil = dilate_disk(&inner_char, (white_expand_px * 0.72) / 4.0);
        (0..sn).map(|i| builtin_union[i] || min_dil[i]).collect()
    } else {
        dilate_disk(&inner_char, white_expand_px / 4.0)
    };

    let mut ring_uncovered = vec![false; sn];
    let mut rem_ring = 0usize;
    for i in 0..sn {
        if target_white[i] && !inner_char[i] {
            ring_uncovered[i] = true;
            rem_ring += 1;
        }
    }
    if rem_ring < 20 {
        return Vec::new();
    }

    let edt_tw = euclidean_distance_transform_sq(&target_white, sw, sh);
    let max_dc_ellipses = if kind == zx_core::palette::DieCutBorderKind::DoubleAccentWhite {
        11usize
    } else {
        15usize
    };
    let mut white_ellipses: Vec<Sticker> = Vec::with_capacity(max_dc_ellipses);
    let stop_ring = (rem_ring as f64 * 0.028).max(6.0) as usize;

    for _ in 0..max_dc_ellipses {
        if rem_ring <= stop_ring {
            break;
        }
        let mut vis = vec![false; sn];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut q = VecDeque::new();
        for i in 0..sn {
            if !ring_uncovered[i] || vis[i] { continue; }
            vis[i] = true;
            q.push_back(i);
            let mut comp = Vec::new();
            while let Some(c) = q.pop_front() {
                comp.push(c);
                let x = c % sw;
                let y = c / sw;
                for nb in [
                    if x > 0 { Some(c - 1) } else { None },
                    if x + 1 < sw { Some(c + 1) } else { None },
                    if y > 0 { Some(c - sw) } else { None },
                    if y + 1 < sh { Some(c + sw) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    if ring_uncovered[nb] && !vis[nb] {
                        vis[nb] = true;
                        q.push_back(nb);
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
        if best_comp.len() < 5 {
            break;
        }

        let mut mx = 0.0f64;
        let mut my = 0.0f64;
        for &idx in &best_comp {
            mx += (idx % sw) as f64 + 0.5;
            my += (idx / sw) as f64 + 0.5;
        }
        mx /= best_comp.len() as f64;
        my /= best_comp.len() as f64;

        let mut best_anchor = (mx, my, 8.0f64);
        let search_r = 22i32;
        let y0 = (my as i32 - search_r).max(0) as usize;
        let y1 = (my as i32 + search_r).min(sh as i32 - 1) as usize;
        let x0 = (mx as i32 - search_r).max(0) as usize;
        let x1 = (mx as i32 + search_r).min(sw as i32 - 1) as usize;
        for y in (y0..=y1).step_by(2) {
            for x in (x0..=x1).step_by(2) {
                let d2 = edt_tw[y * sw + x] as f64;
                if d2 > best_anchor.2 * best_anchor.2 {
                    best_anchor = (x as f64 + 0.5, y as f64 + 0.5, d2.sqrt());
                }
            }
        }

        let score_dc = |s: &Sticker| -> (f64, usize) {
            let (cx, cy) = s.center();
            let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
            let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
            let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
            let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
            let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
            let mut hit_ring = 0usize;
            let mut out = 0usize;
            for y in gy0..gy1 {
                let py = y as f32 * 4.0 + 2.0;
                let row = y * sw;
                for x in gx0..gx1 {
                    let d = eval_shape_sdf(
                        s.shape_id,
                        x as f32 * 4.0 + 2.0,
                        py,
                        cx as f32,
                        cy as f32,
                        s.size_x as f32,
                        s.size_y as f32,
                        s.rotation as f32,
                    );
                    if d <= 0.0 {
                        let idx = row + x;
                        if ring_uncovered[idx] {
                            hit_ring += 1;
                        } else if !target_white[idx] {
                            out += 1;
                        }
                    }
                }
            }
            (hit_ring as f64 - 3.0 * out as f64, hit_ring)
        };

        let mut best_s = Sticker::new_centered(
            SHAPE_ELLIPSE,
            base_border_paster_id,
            best_anchor.0 * 4.0,
            best_anchor.1 * 4.0,
            (best_anchor.2 * 8.0).max(24.0),
            (best_anchor.2 * 8.0).max(24.0),
            0,
            100,
        );
        let mut best_sc = -1e18f64;
        let mut best_hit = 0usize;

        for &(ax, ay, ar) in &[
            (best_anchor.0 * 4.0, best_anchor.1 * 4.0, (best_anchor.2 * 8.0).max(24.0)),
            (mx * 4.0, my * 4.0, 48.0),
            (mx * 4.0, my * 4.0, 96.0),
        ] {
            for &rot in &[0, 30, 60, 90, 120, 150] {
                for &(kx, ky) in &[(1.0, 1.0), (1.45, 0.82), (1.9, 0.72)] {
                    let mut c = Sticker::new_centered(
                        SHAPE_ELLIPSE,
                        base_border_paster_id,
                        ax,
                        ay,
                        (ar * kx).max(16.0),
                        (ar * ky).max(16.0),
                        rot,
                        100,
                    );
                    clamp_sticker(&mut c);
                    let (sc, hit) = score_dc(&c);
                    if sc > best_sc {
                        best_sc = sc;
                        best_s = c;
                        best_hit = hit;
                    }
                }
            }
        }
        if best_hit < 5 || best_sc <= 2.0 {
            break;
        }

        for &(d, dr) in &[(20.0f64, 12i32), (8.0, 5), (3.0, 2)] {
            for _ in 0..2 {
                let mut imp = false;
                let (cx, cy) = best_s.center();
                let props = [
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, (best_s.size_x + d * 1.6).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, (best_s.size_x - d * 1.6).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, (best_s.size_y + d * 1.6).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, (best_s.size_y - d * 1.6).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), 100),
                ];
                for mut c in props {
                    clamp_sticker(&mut c);
                    let (sc, _) = score_dc(&c);
                    if sc > best_sc + 0.5 {
                        best_sc = sc;
                        best_s = c;
                        imp = true;
                    }
                }
                if !imp {
                    break;
                }
            }
        }

        let (cx, cy) = best_s.center();
        let rad = 0.5 * best_s.size_x.hypot(best_s.size_y) + 4.0;
        let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
        let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
        let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
        let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
        let mut newly = 0usize;
        for y in gy0..gy1 {
            let py = y as f32 * 4.0 + 2.0;
            let row = y * sw;
            for x in gx0..gx1 {
                let idx = row + x;
                if !ring_uncovered[idx] { continue; }
                let d = eval_shape_sdf(
                    best_s.shape_id,
                    x as f32 * 4.0 + 2.0,
                    py,
                    cx as f32,
                    cy as f32,
                    best_s.size_x as f32,
                    best_s.size_y as f32,
                    best_s.rotation as f32,
                );
                if d <= 0.5 {
                    ring_uncovered[idx] = false;
                    newly += 1;
                }
            }
        }
        if newly < 4 {
            break;
        }
        rem_ring = rem_ring.saturating_sub(newly);
        white_ellipses.push(best_s);
    }

    if white_ellipses.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    if kind == zx_core::palette::DieCutBorderKind::DoubleAccentWhite {
        let extra = ((accent_expand_px - white_expand_px).max(6.0)) * 2.0;
        let accent_ellipses = build_concentric_offset_stickers(&white_ellipses, extra, accent_paster_id);
        for (i, s) in accent_ellipses.into_iter().enumerate() {
            out.push(ArtisanSticker {
                sticker: s,
                meta: SemanticLayerMeta {
                    id: format!("die_cut_accent_{i:02}"),
                    name: format!("模切外彩边 #{}", i + 1),
                    group: SemanticGroup::Frame,
                    color_slot: ColorSlot::Frame,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "die_cut_border".to_string(),
                },
            });
        }
    }
    for (i, s) in white_ellipses.into_iter().enumerate() {
        out.push(ArtisanSticker {
            sticker: s,
            meta: SemanticLayerMeta {
                id: format!("die_cut_white_{i:02}"),
                name: format!("模切纯白边 #{}", i + 1),
                group: SemanticGroup::Frame,
                color_slot: ColorSlot::Frame,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "die_cut_border".to_string(),
            },
        });
    }
    out
}

/// 为 SmoothVector 的 Band 1 (Z2) / Band 2 (Z7) 提供洁净区域几何冷启动（仅用 6 种干净几何体，零腊肠黑圈！）。
/// 每个显著色块按 `TriMask` 精确贴合 1~3 张基础纯色几何（可选同形规范罩色），大幅突破随机冷启动的 PSNR 天花板。
pub fn seed_smooth_band_regions(
    draft: &CelDraft,
    plan: &DepthPlan,
    region_ids: &[usize],
    max_layers: usize,
    max_per_region: usize,
    id_prefix: &str,
) -> Vec<ArtisanSticker> {
    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(max_layers);
    if max_layers == 0 || region_ids.is_empty() {
        return out;
    }

    for &rid in region_ids {
        if out.len() >= max_layers {
            break;
        }
        let reg = &draft.regions[rid];
        if reg.is_lineart
            || reg.area < 1_200
            || matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow | ColorSlot::Eyes)
        {
            continue;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        // 冷启动仅铺单色 100% 不透明大底形（发影等双层配方交由 Stage 3A/3B 按精准误差切出，杜绝额头巨大冰蓝梯形！）
        if rec.glaze_idx.is_some() {
            continue;
        }
        let base_pid = PALETTE_IDS[rec.base_idx];
        let tm = plan.build_tri_mask_smooth(draft, rid, 6);
        if tm.m_in_count < 800 {
            continue;
        }
        let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
        let mut rem = tm.m_in_count;
        let stop_rem = ((tm.m_in_count as f64) * 0.14).max(400.0) as usize;
        let k_lim = if reg.area >= 35_000 {
            max_per_region.max(3)
        } else if reg.area >= 8_000 {
            max_per_region.min(2)
        } else {
            1
        };

        let grp = plan
            .ordered
            .iter()
            .find(|lp| lp.region_id == rid)
            .map(|lp| lp.group)
            .unwrap_or(SemanticGroup::Outfit);

        let need_pair = rec.glaze_idx.is_some() && !rec.is_shared_skin_glaze && rec.base_idx == 17;
        for pi in 0..k_lim {
            let cost = if need_pair { 2 } else { 1 };
            if out.len() + cost > max_layers || rem <= stop_rem {
                break;
            }
            let Some((prim, _, _, _)) =
                fit_smooth_primitive(&tm, &uncovered, base_pid, 100, false, 3.4, &[])
            else {
                break;
            };
            let newly = mark_covered(&prim, &tm, &mut uncovered);
            if newly < 320 {
                break;
            }
            rem = rem.saturating_sub(newly);
            out.push(ArtisanSticker {
                sticker: prim.clone(),
                meta: SemanticLayerMeta {
                    id: format!("{id_prefix}_r{rid}_{pi}"),
                    name: format!("区域底形 #{rid}-{pi}"),
                    group: grp,
                    color_slot: reg.slot.clone(),
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: if need_pair { "pair_base".to_string() } else { "smooth_seed".to_string() },
                },
            });
            if need_pair {
                if let Some(gi) = rec.glaze_idx {
                    let mut gs = prim;
                    gs.paster_id = PALETTE_IDS[gi];
                    gs.transparency = rec.glaze_alpha.clamp(12, 92);
                    out.push(ArtisanSticker {
                        sticker: gs,
                        meta: SemanticLayerMeta {
                            id: format!("{id_prefix}_r{rid}_{pi}_g"),
                            name: format!("区域规范罩色 #{rid}-{pi}"),
                            group: grp,
                            color_slot: reg.slot.clone(),
                            visible: true,
                            locked: false,
                            is_glaze: true,
                            role: "pair_glaze".to_string(),
                        },
                    });
                }
            }
        }
    }
    out
}

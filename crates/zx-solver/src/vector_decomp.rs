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
    clamp_sticker, eval_shape_sdf, ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H,
    CANVAS_W, PALETTE_IDS, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM,
    SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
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
            if reg.is_lineart {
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

            let pboxes: &[[u32; 4]] = if reg.slot == ColorSlot::Eyes || reg.slot == ColorSlot::Skin {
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

// 《诛仙绘境》跨显卡 LIVE 风格解析 SDF 联合优化 Compute Shader (DX12 / Vulkan)
// 完整实现官方全部 8 种贴纸几何体（361360..=361367）的精确有符号距离场与平滑抗锯齿覆盖，
// 在 GPU 上以零竞态 Workgroup 树状归约并行评估候选贴纸的 4D Porter-Duff 加权误差增益。

struct Uniforms {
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
};

struct Candidate {
    cx: f32,
    cy: f32,
    sx: f32,
    sy: f32,
    cos_r: f32,
    sin_r: f32,
    shape_idx: u32,
    alpha: f32,
    pr: f32,
    pg: f32,
    pb: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> cands: array<Candidate>;
@group(0) @binding(2) var<storage, read> target_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> under_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> over_buf: array<vec4<f32>>; // xyz = over_rgb, w = trans
@group(0) @binding(5) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> partial_gains: array<f32>;

var<workgroup> wg_pair: array<vec2<f32>, 256>;

fn dist_seg_sq(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let ex = bx - ax;
    let ey = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let e2 = ex * ex + ey * ey;
    var t: f32 = 0.0;
    if (e2 > 1e-10) {
        t = clamp((wx * ex + wy * ey) / e2, 0.0, 1.0);
    }
    let cx = wx - ex * t;
    let cy = wy - ey * t;
    return cx * cx + cy * cy;
}

fn ray_cross(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    let cond = (ay > py) != (by > py);
    if (!cond) {
        return false;
    }
    let x_int = ax + (py - ay) * (bx - ax) / (by - ay);
    return px < x_int;
}

fn sdf_poly3(lx: f32, ly: f32, sx: f32, sy: f32, p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>) -> f32 {
    var verts: array<vec2<f32>, 3> = array<vec2<f32>, 3>(p0, p1, p2);
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 2u;
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let ax = verts[j].x * sx;
        let ay = verts[j].y * sy;
        let bx = verts[i].x * sx;
        let by = verts[i].y * sy;
        min_d2 = min(min_d2, dist_seg_sq(lx, ly, ax, ay, bx, by));
        if (ray_cross(lx, ly, ax, ay, bx, by)) { inside = !inside; }
        j = i;
    }
    let d = sqrt(min_d2);
    return select(d, -d, inside);
}

fn sdf_poly4(lx: f32, ly: f32, sx: f32, sy: f32, p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>) -> f32 {
    var verts: array<vec2<f32>, 4> = array<vec2<f32>, 4>(p0, p1, p2, p3);
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 3u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let ax = verts[j].x * sx;
        let ay = verts[j].y * sy;
        let bx = verts[i].x * sx;
        let by = verts[i].y * sy;
        min_d2 = min(min_d2, dist_seg_sq(lx, ly, ax, ay, bx, by));
        if (ray_cross(lx, ly, ax, ay, bx, by)) { inside = !inside; }
        j = i;
    }
    let d = sqrt(min_d2);
    return select(d, -d, inside);
}

fn sdf_hexagon(lx: f32, ly: f32, sx: f32, sy: f32) -> f32 {
    var verts: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
        vec2<f32>(-0.25, -0.433013),
        vec2<f32>( 0.25, -0.433013),
        vec2<f32>( 0.50,  0.0),
        vec2<f32>( 0.25,  0.433013),
        vec2<f32>(-0.25,  0.433013),
        vec2<f32>(-0.50,  0.0)
    );
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 5u;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let ax = verts[j].x * sx;
        let ay = verts[j].y * sy;
        let bx = verts[i].x * sx;
        let by = verts[i].y * sy;
        min_d2 = min(min_d2, dist_seg_sq(lx, ly, ax, ay, bx, by));
        if (ray_cross(lx, ly, ax, ay, bx, by)) { inside = !inside; }
        j = i;
    }
    let d = sqrt(min_d2);
    return select(d, -d, inside);
}

fn sdf_star(lx: f32, ly: f32, sx: f32, sy: f32) -> f32 {
    var verts: array<vec2<f32>, 10> = array<vec2<f32>, 10>(
        vec2<f32>( 0.0,      -0.475528),
        vec2<f32>( 0.118034, -0.112257),
        vec2<f32>( 0.50,     -0.112257),
        vec2<f32>( 0.190983,  0.112257),
        vec2<f32>( 0.309017,  0.475528),
        vec2<f32>( 0.0,       0.251014),
        vec2<f32>(-0.309017,  0.475528),
        vec2<f32>(-0.190983,  0.112257),
        vec2<f32>(-0.50,     -0.112257),
        vec2<f32>(-0.118034, -0.112257)
    );
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 9u;
    for (var i: u32 = 0u; i < 10u; i = i + 1u) {
        let ax = verts[j].x * sx;
        let ay = verts[j].y * sy;
        let bx = verts[i].x * sx;
        let by = verts[i].y * sy;
        min_d2 = min(min_d2, dist_seg_sq(lx, ly, ax, ay, bx, by));
        if (ray_cross(lx, ly, ax, ay, bx, by)) { inside = !inside; }
        j = i;
    }
    let d = sqrt(min_d2);
    return select(d, -d, inside);
}

fn sdf_heart(lx: f32, ly: f32, sx: f32, sy: f32) -> f32 {
    // 44 顶点对称高保真官方心形多边形（与 zx-core HEART_HALF / 86.0 100% 一致）
    var verts: array<vec2<f32>, 44> = array<vec2<f32>, 44>(
        vec2<f32>( 0.00000000, -0.20348837),
        vec2<f32>( 0.01744186, -0.25581395),
        vec2<f32>( 0.04069767, -0.30232558),
        vec2<f32>( 0.07558140, -0.33720930),
        vec2<f32>( 0.11046512, -0.36627907),
        vec2<f32>( 0.15116279, -0.38604651),
        vec2<f32>( 0.19186047, -0.39651163),
        vec2<f32>( 0.23837209, -0.39883721),
        vec2<f32>( 0.28488372, -0.39534884),
        vec2<f32>( 0.32558140, -0.38604651),
        vec2<f32>( 0.36627907, -0.36976744),
        vec2<f32>( 0.40697674, -0.34186047),
        vec2<f32>( 0.44186047, -0.30697674),
        vec2<f32>( 0.47093023, -0.25930233),
        vec2<f32>( 0.49069767, -0.20930233),
        vec2<f32>( 0.50000000, -0.15116279),
        vec2<f32>( 0.49534884, -0.09302326),
        vec2<f32>( 0.47674419, -0.03255814),
        vec2<f32>( 0.44186047,  0.03837209),
        vec2<f32>( 0.38953488,  0.10930233),
        vec2<f32>( 0.32558140,  0.17906977),
        vec2<f32>( 0.24418605,  0.24302326),
        vec2<f32>( 0.00000000,  0.40116279),
        vec2<f32>(-0.24418605,  0.24302326),
        vec2<f32>(-0.32558140,  0.17906977),
        vec2<f32>(-0.38953488,  0.10930233),
        vec2<f32>(-0.44186047,  0.03837209),
        vec2<f32>(-0.47674419, -0.03255814),
        vec2<f32>(-0.49534884, -0.09302326),
        vec2<f32>(-0.50000000, -0.15116279),
        vec2<f32>(-0.49069767, -0.20930233),
        vec2<f32>(-0.47093023, -0.25930233),
        vec2<f32>(-0.44186047, -0.30697674),
        vec2<f32>(-0.40697674, -0.34186047),
        vec2<f32>(-0.36627907, -0.36976744),
        vec2<f32>(-0.32558140, -0.38604651),
        vec2<f32>(-0.28488372, -0.39534884),
        vec2<f32>(-0.23837209, -0.39883721),
        vec2<f32>(-0.19186047, -0.39651163),
        vec2<f32>(-0.15116279, -0.38604651),
        vec2<f32>(-0.11046512, -0.36627907),
        vec2<f32>(-0.07558140, -0.33720930),
        vec2<f32>(-0.04069767, -0.30232558),
        vec2<f32>(-0.01744186, -0.25581395)
    );
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 43u;
    for (var i: u32 = 0u; i < 44u; i = i + 1u) {
        let ax = verts[j].x * sx;
        let ay = verts[j].y * sy;
        let bx = verts[i].x * sx;
        let by = verts[i].y * sy;
        min_d2 = min(min_d2, dist_seg_sq(lx, ly, ax, ay, bx, by));
        if (ray_cross(lx, ly, ax, ay, bx, by)) { inside = !inside; }
        j = i;
    }
    let d = sqrt(min_d2);
    return select(d, -d, inside);
}

fn eval_shape_sdf_gpu(c: Candidate, px: f32, py: f32) -> f32 {
    let dx = px - c.cx;
    let dy = py - c.cy;
    let lx = dx * c.cos_r + dy * c.sin_r;
    let ly = -dx * c.sin_r + dy * c.cos_r;
    let hw = max(c.sx * 0.5, 1e-4);
    let hh = max(c.sy * 0.5, 1e-4);

    if (c.shape_idx == 0u) {
        let qx = abs(lx) - hw;
        let qy = abs(ly) - hh;
        return length(vec2<f32>(max(qx, 0.0), max(qy, 0.0))) + min(max(qx, qy), 0.0);
    } else if (c.shape_idx == 1u) {
        return sdf_poly3(lx, ly, c.sx, c.sy, vec2<f32>(0.0, -0.5), vec2<f32>(0.5, 0.5), vec2<f32>(-0.5, 0.5));
    } else if (c.shape_idx == 2u) {
        let nx = lx / hw;
        let ny = ly / hh;
        let k0 = length(vec2<f32>(nx, ny));
        if (k0 < 1e-6) {
            return -min(hw, hh);
        }
        let k1 = length(vec2<f32>(lx / (hw * hw), ly / (hh * hh)));
        return k0 * (k0 - 1.0) / max(k1, 1e-6);
    } else if (c.shape_idx == 3u) {
        return sdf_hexagon(lx, ly, c.sx, c.sy);
    } else if (c.shape_idx == 4u) {
        return sdf_poly4(
            lx, ly, c.sx, c.sy,
            vec2<f32>(-0.3, -0.3), vec2<f32>(0.3, -0.3), vec2<f32>(0.5, 0.3), vec2<f32>(-0.5, 0.3)
        );
    } else if (c.shape_idx == 5u) {
        return sdf_poly4(
            lx, ly, c.sx, c.sy,
            vec2<f32>(-0.5, -0.3125), vec2<f32>(0.1666667, -0.3125), vec2<f32>(0.5, 0.3125), vec2<f32>(-0.1666667, 0.3125)
        );
    } else if (c.shape_idx == 6u) {
        return sdf_heart(lx, ly, c.sx, c.sy);
    } else {
        return sdf_star(lx, ly, c.sx, c.sy);
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>
) {
    let cand_idx = wid.z;
    let lidx = lid.y * 16u + lid.x;
    var val: f32 = 0.0;

    if (cand_idx < u.num_cands && gid.x < u.tile_w && gid.y < u.tile_h) {
        let gx = u.tile_x0 + gid.x;
        let gy = u.tile_y0 + gid.y;
        let pix_idx = gy * u.img_w + gx;
        let ov = over_buf[pix_idx];
        let m = ov.w;
        if (m > 1e-5) {
            let c = cands[cand_idx];
            let sdf = eval_shape_sdf_gpu(c, f32(gx) + 0.5, f32(gy) + 0.5);
            let cov = clamp(0.5 - sdf / max(u.aa_eps, 1e-3), 0.0, 1.0);
            if (cov > 1e-4) {
                let am = c.alpha * cov * m;
                let und = under_buf[pix_idx];
                let tgt = target_buf[pix_idx];
                let dr = tgt.x - (ov.x + m * und.x);
                let dg = tgt.y - (ov.y + m * und.y);
                let db = tgt.z - (ov.z + m * und.z);
                let vr = am * (c.pr - und.x);
                let vg = am * (c.pg - und.y);
                let vb = am * (c.pb - und.z);
                var g = vr * (2.0 * dr - vr) + vg * (2.0 * dg - vg) + vb * (2.0 * db - vb);
                if (u.transparent_mode != 0u) {
                    let dq = tgt.w - (m * und.w);
                    let vq = -am * und.w;
                    g = g + vq * (2.0 * dq - vq);
                }
                val = weight_buf[pix_idx] * g;
            }
        }
    }

    wg_pair[lidx] = vec2<f32>(val, 0.0);
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lidx < stride) {
            wg_pair[lidx] = wg_pair[lidx] + wg_pair[lidx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lidx == 0u && cand_idx < u.num_cands) {
        let tile_idx = wid.y * nwg.x + wid.x;
        if (tile_idx < u.tiles_per_cand) {
            partial_gains[cand_idx * u.tiles_per_cand + tile_idx] = wg_pair[0].x;
        }
    }
}

// 10 标量充分统计量 Workgroup 树状归约入口（复用 2 KB wg_pair 共享内存，<= 4 KB 核显兼容）
// 输出顺序：(sm2, smdr, smdg, smdb, smud, sm2ur, sm2ug, sm2ub, sm2u2, vis_cov)
@compute @workgroup_size(16, 16, 1)
fn eval_stats(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>
) {
    let cand_idx = wid.z;
    let lidx = lid.y * 16u + lid.x;

    var s0: f32 = 0.0; // sm2
    var s1: f32 = 0.0; // smdr
    var s2: f32 = 0.0; // smdg
    var s3: f32 = 0.0; // smdb
    var s4: f32 = 0.0; // smud
    var s5: f32 = 0.0; // sm2ur
    var s6: f32 = 0.0; // sm2ug
    var s7: f32 = 0.0; // sm2ub
    var s8: f32 = 0.0; // sm2u2
    var s9: f32 = 0.0; // vis_cov

    if (cand_idx < u.num_cands && gid.x < u.tile_w && gid.y < u.tile_h) {
        let gx = u.tile_x0 + gid.x;
        let gy = u.tile_y0 + gid.y;
        let pix_idx = gy * u.img_w + gx;
        let ov = over_buf[pix_idx];
        let m = ov.w;
        if (m > 1e-5) {
            let c = cands[cand_idx];
            let sdf = eval_shape_sdf_gpu(c, f32(gx) + 0.5, f32(gy) + 0.5);
            let cov = clamp(0.5 - sdf / max(u.aa_eps, 1e-3), 0.0, 1.0);
            if (cov > 1e-4) {
                let mc = cov * m;
                let w = weight_buf[pix_idx];
                let wm = w * mc;
                let wm2 = wm * mc;
                let und = under_buf[pix_idx];
                let tgt = target_buf[pix_idx];
                let dr = tgt.x - (ov.x + m * und.x);
                let dg = tgt.y - (ov.y + m * und.y);
                let db = tgt.z - (ov.z + m * und.z);

                s0 = wm2;
                s1 = wm * dr;
                s2 = wm * dg;
                s3 = wm * db;
                s5 = wm2 * und.x;
                s6 = wm2 * und.y;
                s7 = wm2 * und.z;

                var ud = und.x * dr + und.y * dg + und.z * db;
                var u2 = und.x * und.x + und.y * und.y + und.z * und.z;
                if (u.transparent_mode != 0u) {
                    let dq = tgt.w - (m * und.w);
                    ud = ud + und.w * dq;
                    u2 = u2 + und.w * und.w;
                }
                s4 = wm * ud;
                s8 = wm2 * u2;
                s9 = mc;
            }
        }
    }

    for (var p: u32 = 0u; p < 5u; p = p + 1u) {
        var pair_val = vec2<f32>(0.0, 0.0);
        if (p == 0u) {
            pair_val = vec2<f32>(s0, s1);
        } else if (p == 1u) {
            pair_val = vec2<f32>(s2, s3);
        } else if (p == 2u) {
            pair_val = vec2<f32>(s4, s5);
        } else if (p == 3u) {
            pair_val = vec2<f32>(s6, s7);
        } else {
            pair_val = vec2<f32>(s8, s9);
        }

        wg_pair[lidx] = pair_val;
        workgroupBarrier();

        var stride: u32 = 128u;
        loop {
            if (stride == 0u) { break; }
            if (lidx < stride) {
                wg_pair[lidx] = wg_pair[lidx] + wg_pair[lidx + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (lidx == 0u && cand_idx < u.num_cands) {
            let tile_idx = wid.y * nwg.x + wid.x;
            if (tile_idx < u.tiles_per_cand) {
                let base_out = (cand_idx * u.tiles_per_cand + tile_idx) * 10u + p * 2u;
                partial_gains[base_out] = wg_pair[0].x;
                partial_gains[base_out + 1u] = wg_pair[0].y;
            }
        }
        workgroupBarrier();
    }
}

// 6 维可微连续 SDF 梯度与损失 Workgroup 树状归约入口（复用 2 KB wg_pair 共享内存，<= 4 KB 核显兼容）
// 输出顺序：[d_cx, d_cy, d_sx, d_sy, d_rot(deg^-1), loss]（每 tile 占用 6 个 f32）
@compute @workgroup_size(16, 16, 1)
fn eval_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>
) {
    let cand_idx = wid.z;
    let lidx = lid.y * 16u + lid.x;

    var g0: f32 = 0.0; // d_cx
    var g1: f32 = 0.0; // d_cy
    var g2: f32 = 0.0; // d_sx
    var g3: f32 = 0.0; // d_sy
    var g4: f32 = 0.0; // d_rot (deg^-1)
    var g5: f32 = 0.0; // loss

    if (cand_idx < u.num_cands && gid.x < u.tile_w && gid.y < u.tile_h) {
        let gx = u.tile_x0 + gid.x;
        let gy = u.tile_y0 + gid.y;
        let pix_idx = gy * u.img_w + gx;
        let px = f32(gx) + 0.5;
        let py = f32(gy) + 0.5;

        let c = cands[cand_idx];
        let ov = over_buf[pix_idx];
        let m = ov.w;
        let und = under_buf[pix_idx];
        let tgt = target_buf[pix_idx];
        let w = weight_buf[pix_idx];
        let eps = max(u.aa_eps, 1e-3);

        var cov: f32 = 0.0;
        if (m > 1e-5) {
            let sdf = eval_shape_sdf_gpu(c, px, py);
            cov = clamp(0.5 - sdf / eps, 0.0, 1.0);
        }

        let am = c.alpha * cov * m;
        let pred_r = ov.x + m * und.x + am * (c.pr - und.x);
        let pred_g = ov.y + m * und.y + am * (c.pg - und.y);
        let pred_b = ov.z + m * und.z + am * (c.pb - und.z);

        let err_r = pred_r - tgt.x;
        let err_g = pred_g - tgt.y;
        let err_b = pred_b - tgt.z;
        var pix_loss = err_r * err_r + err_g * err_g + err_b * err_b;

        var err_q: f32 = 0.0;
        if (u.transparent_mode != 0u) {
            let pred_q = m * und.w - am * und.w;
            err_q = pred_q - tgt.w;
            pix_loss = pix_loss + err_q * err_q;
        }
        // 轻量局部亚像素边界带宽平滑正则（C1 连续：cov=0/1 导数为 0，零跨线程组共享状态）
        let in_band = m > 1e-5 && cov > 0.0 && cov < 1.0 && w > 0.0;
        if (in_band) {
            let c1 = cov * (1.0 - cov);
            pix_loss = pix_loss + 16.0 * c1 * c1;
        }
        g5 = w * pix_loss;

        if (in_band) {
            var dL_dcov = 2.0 * c.alpha * m * (
                err_r * (c.pr - und.x)
                + err_g * (c.pg - und.y)
                + err_b * (c.pb - und.z)
            );
            if (u.transparent_mode != 0u) {
                dL_dcov = dL_dcov - 2.0 * c.alpha * m * err_q * und.w;
            }
            dL_dcov = dL_dcov + 32.0 * cov * (1.0 - cov) * (1.0 - 2.0 * cov);
            let dL_dd = w * dL_dcov * (-1.0 / eps);

            let d_xy: f32 = 0.25;
            let d_s_base: f32 = max(0.25, 0.01 * max(c.sx, c.sy));
            let d_rot: f32 = 0.5;
            let cos_d: f32 = 0.99996192306;
            let sin_d: f32 = 0.00872653550;

            var c_tmp = c;
            c_tmp.cx = c.cx + d_xy;
            let d_cx_p = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.cx = c.cx - d_xy;
            let d_cx_m = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.cx = c.cx;

            c_tmp.cy = c.cy + d_xy;
            let d_cy_p = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.cy = c.cy - d_xy;
            let d_cy_m = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.cy = c.cy;

            let sx_p = c.sx + d_s_base;
            let sx_m = max(c.sx - d_s_base, 1.0);
            c_tmp.sx = sx_p;
            let d_sx_p = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.sx = sx_m;
            let d_sx_m = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.sx = c.sx;

            let sy_p = c.sy + d_s_base;
            let sy_m = max(c.sy - d_s_base, 1.0);
            c_tmp.sy = sy_p;
            let d_sy_p = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.sy = sy_m;
            let d_sy_m = eval_shape_sdf_gpu(c_tmp, px, py);
            c_tmp.sy = c.sy;

            c_tmp.cos_r = c.cos_r * cos_d - c.sin_r * sin_d;
            c_tmp.sin_r = c.sin_r * cos_d + c.cos_r * sin_d;
            let d_rot_p = eval_shape_sdf_gpu(c_tmp, px, py);

            c_tmp.cos_r = c.cos_r * cos_d + c.sin_r * sin_d;
            c_tmp.sin_r = c.sin_r * cos_d - c.cos_r * sin_d;
            let d_rot_m = eval_shape_sdf_gpu(c_tmp, px, py);

            g0 = dL_dd * ((d_cx_p - d_cx_m) / (2.0 * d_xy));
            g1 = dL_dd * ((d_cy_p - d_cy_m) / (2.0 * d_xy));
            g2 = dL_dd * ((d_sx_p - d_sx_m) / max(sx_p - sx_m, 1e-4));
            g3 = dL_dd * ((d_sy_p - d_sy_m) / max(sy_p - sy_m, 1e-4));
            g4 = dL_dd * ((d_rot_p - d_rot_m) / (2.0 * d_rot));
        }
    }

    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        var pair_val = vec2<f32>(0.0, 0.0);
        if (p == 0u) {
            pair_val = vec2<f32>(g0, g1);
        } else if (p == 1u) {
            pair_val = vec2<f32>(g2, g3);
        } else {
            pair_val = vec2<f32>(g4, g5);
        }

        wg_pair[lidx] = pair_val;
        workgroupBarrier();

        var stride: u32 = 128u;
        loop {
            if (stride == 0u) { break; }
            if (lidx < stride) {
                wg_pair[lidx] = wg_pair[lidx] + wg_pair[lidx + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (lidx == 0u && cand_idx < u.num_cands) {
            let tile_idx = wid.y * nwg.x + wid.x;
            if (tile_idx < u.tiles_per_cand) {
                let base_out = (cand_idx * u.tiles_per_cand + tile_idx) * 6u + p * 2u;
                partial_gains[base_out] = wg_pair[0].x;
                partial_gains[base_out + 1u] = wg_pair[0].y;
            }
        }
        workgroupBarrier();
    }
}

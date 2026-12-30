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

var<workgroup> wg_sum: array<f32, 256>;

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

fn sdf_poly3(lx: f32, ly: f32, sx: f32, sy: f32, v0: vec2<f32>, v1: vec2<f32>, v2: vec2<f32>) -> f32 {
    var verts: array<vec2<f32>, 3> = array<vec2<f32>, 3>(v0, v1, v2);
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

fn sdf_poly4(lx: f32, ly: f32, sx: f32, sy: f32, v0: vec2<f32>, v1: vec2<f32>, v2: vec2<f32>, v3: vec2<f32>) -> f32 {
    var verts: array<vec2<f32>, 4> = array<vec2<f32>, 4>(v0, v1, v2, v3);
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
    // 16 顶点对称高保真官方心形多边形（与 zx-core HEART_HALF 同源）
    var verts: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
        vec2<f32>( 0.0,      -0.203488),
        vec2<f32>( 0.075581, -0.337209),
        vec2<f32>( 0.191860, -0.396512),
        vec2<f32>( 0.325581, -0.386047),
        vec2<f32>( 0.441860, -0.306977),
        vec2<f32>( 0.500000, -0.151163),
        vec2<f32>( 0.441860,  0.038372),
        vec2<f32>( 0.325581,  0.179070),
        vec2<f32>( 0.0,       0.401163),
        vec2<f32>(-0.325581,  0.179070),
        vec2<f32>(-0.441860,  0.038372),
        vec2<f32>(-0.500000, -0.151163),
        vec2<f32>(-0.441860, -0.306977),
        vec2<f32>(-0.325581, -0.386047),
        vec2<f32>(-0.191860, -0.396512),
        vec2<f32>(-0.075581, -0.337209)
    );
    var min_d2: f32 = 1e20;
    var inside: bool = false;
    var j: u32 = 15u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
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

    wg_sum[lidx] = val;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lidx < stride) {
            wg_sum[lidx] = wg_sum[lidx] + wg_sum[lidx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lidx == 0u && cand_idx < u.num_cands) {
        let tile_idx = wid.y * nwg.x + wid.x;
        if (tile_idx < u.tiles_per_cand) {
            partial_gains[cand_idx * u.tiles_per_cand + tile_idx] = wg_sum[0];
        }
    }
}

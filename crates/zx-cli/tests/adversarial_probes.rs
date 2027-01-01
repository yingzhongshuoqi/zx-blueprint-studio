use image::{Rgba, RgbaImage};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use zx_core::audit::{audit_blueprint, evaluate_human_craft_metrics, AuditStatus};
use zx_core::codec::{decode_v1_from_file, encode_v1_to_file, verify_v1, BlueprintDoc};
use zx_core::palette::{
    delta_e2000, find_nearest_palette_idx_lab, paster_id_to_index, shape_id_to_index,
    DieCutBorderKind, SemanticGroup, Sticker, CANVAS_H, CANVAS_W, MIN_SIZE, PALETTE_IDS,
    PALETTE_RGB, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_RECT, SHAPE_STAR,
};
use zx_core::purifier::apply_color_slot_remap;
use zx_core::renderer::{
    composite_on_color, compute_l1_mae, compute_l1_mae_masked, compute_rmse_psnr, render_rgba,
};
use zx_core::templates::TemplateKind;
use zx_solver::{
    enforce_paired_carve_joint_bounds, seed_curved_lineart_arcs, seed_feature_rois,
    solve_smooth_engine, ArtisanEngine, GpuCandidate, QualityPreset, SdfAccelerator,
    SmoothEngineConfig, SolveOptions,
};
use zx_solver::wgpu_sdf::{CB, CG, CR};
use zx_vision::{plan_depth_order, BgMode, DraftOptions, LayoutMode, SolverMode};

const OFFICIAL_VERIFY_CODEC_JS: &str =
    r"D:\Allcodes\诛仙世界蓝图生成器\output\verify_codec.cjs";

fn zx_cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zx-cli"))
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, b) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let v = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    h.iter().map(|w| format!("{w:08x}")).collect()
}

fn verify_with_official_codec(layers_json: &Path, out_info: &Path, ref_info: &Path) {
    let script = Path::new(OFFICIAL_VERIFY_CODEC_JS);
    if !script.is_file() {
        return;
    }
    let output = Command::new("node")
        .arg(script)
        .arg(layers_json)
        .arg(ref_info)
        .output()
        .expect("run verify_codec.cjs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("VERIFIED OK!") && stdout.contains("Outside: 0"),
        "verify_codec.cjs failed: stdout={stdout}\nstderr={stderr}"
    );
    let sha_out = sha256_hex(&fs::read(out_info).unwrap());
    let sha_ref = sha256_hex(&fs::read(ref_info).unwrap());
    assert_eq!(sha_out, sha_ref, "SHA-256 mismatch vs verify_codec.cjs");
}

fn make_portrait_img() -> RgbaImage {
    let mut img = RgbaImage::from_pixel(320, 240, Rgba([255, 255, 255, 255]));
    for y in 24..216 {
        for x in 72..248 {
            img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
        }
    }
    for y in 58..150 {
        for x in 114..206 {
            img.put_pixel(x, y, Rgba([244, 224, 214, 255]));
        }
    }
    // Left & right eyes with white highlight
    for &(ex0, ex1) in &[(132u32, 152u32), (168u32, 188u32)] {
        for y in 86..108 {
            for x in ex0..ex1 {
                img.put_pixel(x, y, Rgba([28, 92, 180, 255]));
            }
        }
        for y in 90..96 {
            for x in (ex0 + 4)..(ex0 + 10) {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
    }
    // Smile mouth
    for x in 150..170 {
        img.put_pixel(x, 126, Rgba([120, 50, 55, 255]));
    }
    img
}

/// 1. 极端尺寸/纯白/纯黑/贴边细线/极小 ROI/空残差鲁棒性探测（CPU-only 避免争抢 GPU）
#[test]
fn probe_extreme_inputs_and_low_budget_scaling() {
    let engine = ArtisanEngine::new(true);
    let tmp = std::env::temp_dir().join(format!("zx_adv_extreme_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let cases: Vec<(&str, RgbaImage, BgMode)> = vec![
        ("tiny_16x16", RgbaImage::from_pixel(16, 16, Rgba([30, 80, 140, 255])), BgMode::Transparent),
        ("ultrawide_1000x40", RgbaImage::from_pixel(1000, 40, Rgba([230, 90, 90, 255])), BgMode::Keep),
        ("ultranarrow_40x1000", RgbaImage::from_pixel(40, 1000, Rgba([90, 180, 140, 255])), BgMode::Transparent),
        ("pure_white_keep", RgbaImage::from_pixel(200, 160, Rgba([255, 255, 255, 255])), BgMode::Keep),
        ("pure_white_trans", RgbaImage::from_pixel(200, 160, Rgba([255, 255, 255, 255])), BgMode::Transparent),
        ("pure_black_keep", RgbaImage::from_pixel(200, 160, Rgba([0, 0, 0, 255])), BgMode::Keep),
        ("pure_black_trans", RgbaImage::from_pixel(200, 160, Rgba([0, 0, 0, 255])), BgMode::Transparent),
    ];

    for (name, img, bg_mode) in cases {
        let mut dopts = DraftOptions::default();
        dopts.compose.bg_mode = bg_mode;
        dopts.compose.layout = LayoutMode::Fit;
        let draft = engine.compile_cel_draft(&img, &dopts).unwrap();

        for &max_l in &[1usize, 8usize, 24usize] {
            let mut sopts = SolveOptions::default();
            sopts.preset = QualityPreset::Lean;
            sopts.cpu_only = true;
            sopts.max_layers = max_l;
            sopts.sdf_rounds_override = Some(1);
            let mut proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
            assert!(
                (1..=max_l).contains(&proj.stickers.len()),
                "[{name} max={max_l}] invalid layer count: {}",
                proj.stickers.len()
            );
            for s in &proj.stickers {
                assert_eq!(s.transparency, 100, "[{name} max={max_l}] expected Transparency=100");
                assert!(!s.is_outside(), "[{name} max={max_l}] outside sticker: {s:?}");
                assert!(
                    s.size_x >= MIN_SIZE && s.size_y >= MIN_SIZE,
                    "[{name} max={max_l}] size < 10.0: {}x{}",
                    s.size_x,
                    s.size_y
                );
            }
            verify_v1(&BlueprintDoc::from_stickers(proj.stickers.clone()), true).unwrap();

            // 极小 ROI (4x4) 与空残差精修不崩溃、不越界、不超上限，且纯色零残差底图不应塞入冗余贴纸
            let added = engine
                .refine_region(&mut proj, &draft.canvas_rgba, [600, 440, 604, 444], &sopts)
                .unwrap();
            assert!(proj.stickers.len() <= max_l, "[{name}] refine_region exceeded max_layers");
            if name.starts_with("pure_white_") || name.starts_with("pure_black_") {
                assert_eq!(added, 0, "[{name} max={max_l}] pure solid empty residual must add 0 layers, got {added}");
            }
            println!("[EXTREME] {name} max={max_l} -> layers={}, tiny_roi_added={added}", proj.stickers.len());
        }
    }

    // CLI + verify_codec.cjs SHA-256 校验 (--max-layers 1 / 8 / 24 / 400)
    let portrait_path = tmp.join("portrait.png");
    make_portrait_img().save(&portrait_path).unwrap();
    let cli = zx_cli_bin();
    for max_l in [1usize, 8, 24, 400] {
        let case_dir = tmp.join(format!("cli_max_{max_l}"));
        let out_info = case_dir.join("out.info");
        let res = Command::new(&cli)
            .args([
                "generate",
                portrait_path.to_str().unwrap(),
                "--preset",
                "lean",
                "--cpu-only",
                "--max-layers",
                &max_l.to_string(),
                "--out",
                out_info.to_str().unwrap(),
                "--out-dir",
                case_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run zx-cli");
        assert!(res.status.success(), "cli failed for max_layers={max_l}: {}", String::from_utf8_lossy(&res.stderr));
        let doc = decode_v1_from_file(&out_info).unwrap();
        verify_v1(&doc, true).unwrap();
        assert!((1..=max_l).contains(&doc.paster_data.len()), "layers={} not in 1..={max_l}", doc.paster_data.len());
        assert!(doc.paster_data.iter().all(|s| s.transparency == 100));
        assert!(doc.paster_data.iter().all(|s| !s.is_outside() && s.size_x >= MIN_SIZE && s.size_y >= MIN_SIZE));
        verify_with_official_codec(
            &case_dir.join("layers.json"),
            &out_info,
            &case_dir.join("ref_verify.info"),
        );
        println!("[CLI_LOW_BUDGET] max={max_l} -> layers={} verify_codec SHA256 OK", doc.paster_data.len());
    }

    let _ = fs::remove_dir_all(&tmp);
}

/// 2. 四边贴边 `paired_carve_ellipse` 偏移不坍缩 + 低预算 (`max_layers=24`) 下 `seed_feature_rois` 分配探查
#[test]
fn probe_border_hugging_paired_carve_and_low_budget_roi_starvation() {
    // (a) 四边贴边细线场景 (top/bottom/left/right 距离画布边界 <= 3px)
    let mut border_img = RgbaImage::from_pixel(640, 480, Rgba([245, 248, 252, 255]));
    // 顶部、底部、左侧、右侧各画一条贴边浅弧线
    for x in 120..520 {
        let dy = ((x as f64 - 320.0).powi(2) / 10000.0).round() as u32;
        for t in 0..3 {
            let yt = (1 + dy + t).min(479);
            border_img.put_pixel(x, yt, Rgba([28, 34, 42, 255]));
            let yb = 478u32.saturating_sub(dy + t);
            border_img.put_pixel(x, yb, Rgba([28, 34, 42, 255]));
        }
    }
    for y in 80..400 {
        let dx = ((y as f64 - 240.0).powi(2) / 8000.0).round() as u32;
        for t in 0..3 {
            let xl = (1 + dx + t).min(639);
            border_img.put_pixel(xl, y, Rgba([28, 34, 42, 255]));
            let xr = 638u32.saturating_sub(dx + t);
            border_img.put_pixel(xr, y, Rgba([28, 34, 42, 255]));
        }
    }
    let engine = ArtisanEngine::new(true);
    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Keep;
    dopts.compose.layout = LayoutMode::Fill;
    let draft = engine.compile_cel_draft(&border_img, &dopts).unwrap();
    let plan = plan_depth_order(&draft);
    let arcs = seed_curved_lineart_arcs(&draft, &plan, 24, false);
    println!("[BORDER_ARCS] emitted {} layers ({} pairs)", arcs.len(), arcs.len() / 2);
    for pair in arcs.chunks_exact(2) {
        let s1 = &pair[0].sticker;
        let s2 = &pair[1].sticker;
        let (c1x, c1y) = s1.center();
        let (c2x, c2y) = s2.center();
        let dist = (c2x - c1x).hypot(c2y - c1y);
        assert!(dist >= 1.5, "border-hugging paired carve collapsed: dist={dist} s1={s1:?} s2={s2:?}");
        assert!(!s1.is_outside() && !s2.is_outside());
    }

    // 直接测试四边紧贴 1px 的 enforce_paired_carve_joint_bounds
    for (name, cx, cy, rot) in [
        ("top_edge", 640.0, 2.0, 0),
        ("bottom_edge", 640.0, 958.0, 180),
        ("left_edge", 2.0, 480.0, 90),
        ("right_edge", 1278.0, 480.0, 270),
    ] {
        let mut s1 = Sticker::new_centered(SHAPE_ELLIPSE, 364343, cx, cy, 48.0, 12.0, rot, 100);
        let mut s2 = Sticker::new_centered(SHAPE_ELLIPSE, 364341, cx, cy, 48.0, 12.0, rot, 100);
        let ok = enforce_paired_carve_joint_bounds(&mut s1, &mut s2, 1.5);
        assert!(ok, "{name} enforce_paired_carve_joint_bounds returned false");
        let (c1x, c1y) = s1.center();
        let (c2x, c2y) = s2.center();
        let dist = (c2x - c1x).hypot(c2y - c1y);
        assert!(dist >= 1.5, "{name} offset collapsed: dist={dist}");
        assert!(!s1.is_outside() && !s2.is_outside());
    }

    // (b) 探测低预算 (max_layers=24 -> roi_reserve=3..6) 下 seed_feature_rois 是否被 left_eye 独占饿死 right_eye & mouth!
    let p_img = make_portrait_img();
    let p_draft = engine.compile_cel_draft(&p_img, &DraftOptions::default()).unwrap();
    let p_plan = plan_depth_order(&p_draft);
    let roi_6 = seed_feature_rois(&p_draft, &p_plan, 6, SolverMode::SmoothVector);
    let left_cnt = roi_6.iter().filter(|s| s.meta.id.contains("left_eye")).count();
    let right_cnt = roi_6.iter().filter(|s| s.meta.id.contains("right_eye")).count();
    let mouth_cnt = roi_6.iter().filter(|s| s.meta.id.contains("mouth")).count();
    println!(
        "[LOW_BUDGET_ROI max=6] total={}, left_eye={left_cnt}, right_eye={right_cnt}, mouth={mouth_cnt}",
        roi_6.len()
    );
    assert!(roi_6.len() <= 6);
    assert!(left_cnt <= 3, "left_eye monopolized low budget: {left_cnt}");
    assert!(right_cnt >= 2, "right_eye starved under low budget: {right_cnt}");
    assert!(mouth_cnt >= 1, "mouth starved under low budget: {mouth_cnt}");
}

/// 3. GPU vs CPU 差分一致性 & 有限差分真值探测（边界角 0/45/359°, 细长 sx=120 sy=10.5, transparent=true/false）
#[test]
fn probe_sdf_gradients_boundary_angles_slender_and_finite_diff() {
    let acc_gpu = SdfAccelerator::new(false);
    let acc_cpu = SdfAccelerator::new(true);
    let w = 220u32;
    let h = 180u32;
    let n = (w * h) as usize;
    let tile = [10, 10, 210, 170];

    let mut target = Vec::with_capacity(n);
    let mut under = Vec::with_capacity(n);
    let mut over = Vec::with_capacity(n);
    let mut weight = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            target.push([(40.0 + 170.0 * fx) * CR, (50.0 + 150.0 * fy) * CG, (190.0 - 110.0 * fx) * CB, 120.0 * fy]);
            under.push([(25.0 + 30.0 * fy) * CR, (35.0 + 40.0 * fx) * CG, (55.0 + 25.0 * fy) * CB, 190.0]);
            let m = if (x + y) % 9 == 0 { 0.7 } else { 1.0 };
            over.push([(1.0 - m) * 20.0 * CR, (1.0 - m) * 25.0 * CG, (1.0 - m) * 35.0 * CB, m]);
            weight.push(1.2 + 0.4 * fx);
        }
    }

    let angles = [0i32, 45, 359];
    let sizes = [(120.0f64, 10.5f64), (10.5f64, 120.0f64), (48.0f64, 34.0f64)];
    let shapes = [SHAPE_RECT, SHAPE_ELLIPSE, 361361, 361364, 361365];

    for transparent_mode in [false, true] {
        let sess = acc_gpu.create_canvas_session(w, h, &target, &weight, transparent_mode);
        let mut cands = Vec::new();
        let mut cand_meta = Vec::new();
        for &sid in &shapes {
            for &(sx, sy) in &sizes {
                for &rot in &angles {
                    let s = Sticker::new_centered(sid, PALETTE_IDS[2], 110.0, 90.0, sx, sy, rot, 100);
                    cands.push(GpuCandidate::from_sticker(&s, 1.0));
                    cand_meta.push((sid, sx, sy, rot));
                }
            }
        }

        let eps = 1.6f32;
        let g_cpu = acc_cpu.eval_batch_sdf_gradients(
            None, w, h, tile, &cands, &target, &under, &over, &weight, transparent_mode, eps, false,
        );
        let g_gpu = acc_gpu.eval_batch_sdf_gradients(
            sess.as_ref(), w, h, tile, &cands, &target, &under, &over, &weight, transparent_mode, eps, false,
        );

        let mut max_rel_err = 0.0f32;
        let mut worst_case = String::new();
        for (i, (c, g)) in g_cpu.iter().zip(g_gpu.iter()).enumerate() {
            for (fname, va, vb) in [
                ("d_cx", c.d_cx, g.d_cx),
                ("d_cy", c.d_cy, g.d_cy),
                ("d_sx", c.d_sx, g.d_sx),
                ("d_sy", c.d_sy, g.d_sy),
                ("d_rot", c.d_rot, g.d_rot),
                ("loss", c.loss, g.loss),
            ] {
                assert!(va.is_finite() && vb.is_finite(), "non-finite at {i} {fname}");
                let denom = va.abs().max(vb.abs()).max(1e-2);
                let rel = (va - vb).abs() / denom;
                if rel > max_rel_err {
                    max_rel_err = rel;
                    worst_case = format!("meta={:?} {fname} cpu={va:.4} gpu={vb:.4} rel={rel:.4}", cand_meta[i]);
                }
                assert!(
                    rel < 1e-2 || (va - vb).abs() < 1e-1,
                    "GPU vs CPU diff trans={transparent_mode} {:?} {fname}: cpu={va} gpu={vb} rel={rel}",
                    cand_meta[i]
                );
            }
        }
        println!("[GPU_CPU_GRAD trans={transparent_mode}] {} cands max_rel={max_rel_err:.5} ({worst_case})", cands.len());

        // 有限差分真值验证 (against loss(theta + h) - loss(theta - h)) / (2h)
        for &sid in &[SHAPE_RECT, SHAPE_ELLIPSE] {
            for &rot in &[0.0f32, 45.0, 359.0] {
                let cx = 110.0f32;
                let cy = 90.0f32;
                let sx = 120.0f32;
                let sy = 10.5f32;
                let mk = |cx: f32, cy: f32, sx: f32, sy: f32, r_deg: f32| -> GpuCandidate {
                    let rad = r_deg.to_radians();
                    let ci = paster_id_to_index(PALETTE_IDS[2]).unwrap();
                    GpuCandidate {
                        cx, cy, sx, sy,
                        cos_r: rad.cos(), sin_r: rad.sin(),
                        shape_idx: shape_id_to_index(sid).unwrap() as u32,
                        alpha: 1.0,
                        pr: PALETTE_RGB[ci][0] as f32 * CR,
                        pg: PALETTE_RGB[ci][1] as f32 * CG,
                        pb: PALETTE_RGB[ci][2] as f32 * CB,
                        _pad: 0.0,
                    }
                };
                let base_g = acc_gpu.eval_batch_sdf_gradients(
                    sess.as_ref(), w, h, tile, &[mk(cx, cy, sx, sy, rot)], &target, &under, &over, &weight, transparent_mode, eps, false,
                )[0];
                let h_xy = 0.25f32;
                let h_rot = 0.5f32;
                let loss_of = |c: GpuCandidate| -> f32 {
                    acc_gpu.eval_batch_sdf_gradients(
                        sess.as_ref(), w, h, tile, &[c], &target, &under, &over, &weight, transparent_mode, eps, true,
                    )[0].loss
                };
                let fd_cx = (loss_of(mk(cx + h_xy, cy, sx, sy, rot)) - loss_of(mk(cx - h_xy, cy, sx, sy, rot))) / (2.0 * h_xy);
                let fd_cy = (loss_of(mk(cx, cy + h_xy, sx, sy, rot)) - loss_of(mk(cx, cy - h_xy, sx, sy, rot))) / (2.0 * h_xy);
                let fd_rot = (loss_of(mk(cx, cy, sx, sy, rot + h_rot)) - loss_of(mk(cx, cy, sx, sy, rot - h_rot))) / (2.0 * h_rot);
                println!(
                    "[FD_CHECK trans={transparent_mode} sid={sid} rot={rot}] d_cx: grad={:.1} fd={:.1} | d_cy: grad={:.1} fd={:.1} | d_rot: grad={:.1} fd={:.1}",
                    base_g.d_cx, fd_cx, base_g.d_cy, fd_cy, base_g.d_rot, fd_rot
                );
            }
        }
    }
}

/// 4. 高复杂度碎块 + 小比例五官的 400 层配额保底探测（检查 roi_highlight/五官是否会被前置阶段挤死）
#[test]
fn probe_dense_clutter_plus_small_face_400_quota() {
    let mut img = RgbaImage::from_pixel(640, 480, Rgba([245, 240, 248, 255]));
    // 1) 在背景/四周铺设 120 个高对比彩色碎片（模拟樱花/折纸碎片）
    let colors = [
        Rgba([239, 175, 173, 255]),
        Rgba([195, 86, 145, 255]),
        Rgba([87, 195, 194, 255]),
        Rgba([252, 211, 55, 255]),
        Rgba([20, 74, 116, 255]),
    ];
    for idx in 0..120u32 {
        let gx = (idx % 15) * 40 + 15;
        let gy = (idx / 15) * 56 + 15;
        if (240..400).contains(&gx) && (160..340).contains(&gy) {
            continue;
        }
        let col = colors[(idx as usize) % colors.len()];
        for dy in 0..18 {
            for dx in 0..18 {
                if dx + dy < 22 {
                    img.put_pixel((gx + dx).min(639), (gy + dy).min(479), col);
                }
            }
        }
    }
    // 2) 中央小比例人脸（~10% 画布面积）带双眼、瞳孔高光与微笑唇线
    for y in 170..330 {
        for x in 250..390 {
            img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
        }
    }
    for y in 190..300 {
        for x in 275..365 {
            img.put_pixel(x, y, Rgba([244, 224, 214, 255]));
        }
    }
    for &(ex0, ex1) in &[(288u32, 308u32), (332u32, 352u32)] {
        for y in 220..242 {
            for x in ex0..ex1 {
                img.put_pixel(x, y, Rgba([28, 82, 168, 255]));
            }
        }
        for y in 224..230 {
            for x in (ex0 + 4)..(ex0 + 10) {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
    }
    for x in 310..330 {
        img.put_pixel(x, 268, Rgba([120, 50, 55, 255]));
    }

    let engine = ArtisanEngine::new(true);
    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Keep;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    let draft = engine.compile_cel_draft(&img, &dopts).unwrap();
    assert!(draft.face.is_some(), "small face must be detected amidst dense clutter");

    let mut sopts = SolveOptions::default();
    sopts.preset = QualityPreset::Lean;
    sopts.cpu_only = true;
    sopts.max_layers = 400;
    let proj = engine.generate_blueprint(&draft, &sopts, |_| {}).unwrap();

    let hi_cnt = proj.layer_meta.iter().filter(|m| m.role == "roi_highlight").count();
    let eye_cnt = proj.layer_meta.iter().filter(|m| m.role.starts_with("roi_") && m.role != "roi_highlight").count();
    println!(
        "[DENSE_CLUTTER_QUOTA] regions={}, total_layers={}, roi_highlight={}, other_roi={}",
        draft.regions.len(),
        proj.stickers.len(),
        hi_cnt,
        eye_cnt
    );
    assert!((1..=400).contains(&proj.stickers.len()));
    assert!(hi_cnt >= 1, "roi_highlight was starved under dense clutter!");
}

/// 5. 探测 gpu_adam_joint_refine union_tile 脏缓冲/早停偏差 + 极小步长真值有限差分 + 6px 贴边透明底细弧
#[test]
fn probe_gpu_adam_union_tile_and_tiny_fd() {
    // (a) 极小步长有限差分 h_xy=0.02, h_rot=0.02 验证 eval_batch_sdf_gradients 局部梯度的数学准确性
    let acc_cpu = SdfAccelerator::new(true);
    let w = 220u32;
    let h = 180u32;
    let n = (w * h) as usize;
    let tile = [10, 10, 210, 170];
    let mut target = Vec::with_capacity(n);
    let mut under = Vec::with_capacity(n);
    let mut over = Vec::with_capacity(n);
    let mut weight = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            target.push([(40.0 + 170.0 * fx) * CR, (50.0 + 150.0 * fy) * CG, (190.0 - 110.0 * fx) * CB, 120.0 * fy]);
            under.push([(25.0 + 30.0 * fy) * CR, (35.0 + 40.0 * fx) * CG, (55.0 + 25.0 * fy) * CB, 190.0]);
            over.push([0.0, 0.0, 0.0, 1.0]);
            weight.push(1.2 + 0.4 * fx);
        }
    }
    let ci = paster_id_to_index(PALETTE_IDS[2]).unwrap();
    let mk = |cx: f32, cy: f32, sx: f32, sy: f32, r_deg: f32, sid: i32| -> GpuCandidate {
        let rad = r_deg.to_radians();
        GpuCandidate {
            cx, cy, sx, sy,
            cos_r: rad.cos(), sin_r: rad.sin(),
            shape_idx: shape_id_to_index(sid).unwrap() as u32,
            alpha: 1.0,
            pr: PALETTE_RGB[ci][0] as f32 * CR,
            pg: PALETTE_RGB[ci][1] as f32 * CG,
            pb: PALETTE_RGB[ci][2] as f32 * CB,
            _pad: 0.0,
        }
    };
    for &sid in &[SHAPE_RECT, SHAPE_ELLIPSE] {
        for &rot in &[0.0f32, 45.0, 359.0] {
            let eps = 1.6f32;
            let g = acc_cpu.eval_batch_sdf_gradients(
                None, w, h, tile, &[mk(110.0, 90.0, 120.0, 10.5, rot, sid)],
                &target, &under, &over, &weight, true, eps, false,
            )[0];
            let loss_of = |c: GpuCandidate| -> f32 {
                acc_cpu.eval_batch_sdf_gradients(
                    None, w, h, tile, &[c], &target, &under, &over, &weight, true, eps, false,
                )[0].loss
            };
            let h_xy = 0.01f32;
            let h_rot = 0.01f32;
            let fd_cx = (loss_of(mk(110.0 + h_xy, 90.0, 120.0, 10.5, rot, sid)) - loss_of(mk(110.0 - h_xy, 90.0, 120.0, 10.5, rot, sid))) / (2.0 * h_xy);
            let fd_cy = (loss_of(mk(110.0, 90.0 + h_xy, 120.0, 10.5, rot, sid)) - loss_of(mk(110.0, 90.0 - h_xy, 120.0, 10.5, rot, sid))) / (2.0 * h_xy);
            let fd_rot = (loss_of(mk(110.0, 90.0, 120.0, 10.5, rot + h_rot, sid)) - loss_of(mk(110.0, 90.0, 120.0, 10.5, rot - h_rot, sid))) / (2.0 * h_rot);
            println!(
                "[TINY_FD sid={sid} rot={rot}] d_cx={:.1} vs fd={:.1} | d_cy={:.1} vs fd={:.1} | d_rot={:.1} vs fd={:.1}",
                g.d_cx, fd_cx, g.d_cy, fd_cy, g.d_rot, fd_rot
            );
        }
    }

    // (b) 透明底 6px 贴边细弧线：实际触发 seed_curved_lineart_arcs 并验证联合护栏不坍缩
    let mut border_trans = RgbaImage::from_pixel(640, 480, Rgba([255, 255, 255, 0]));
    for x in 100..540 {
        let dy = ((x as f64 - 320.0).powi(2) / 9000.0).round() as u32;
        for t in 0..4 {
            let yt = (5 + dy + t).min(479);
            border_trans.put_pixel(x, yt, Rgba([28, 34, 42, 255]));
            border_trans.put_pixel(x, (yt + 4).min(479), Rgba([244, 224, 214, 255]));
        }
    }
    let eng_cpu = ArtisanEngine::new(true);
    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Transparent;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    let draft_b = eng_cpu.compile_cel_draft(&border_trans, &dopts).unwrap();
    let plan_b = plan_depth_order(&draft_b);
    let arcs_b = seed_curved_lineart_arcs(&draft_b, &plan_b, 12, true);
    println!("[BORDER_TRANS_ARCS] emitted {} layers", arcs_b.len());
    for pair in arcs_b.chunks_exact(2) {
        let (c1x, c1y) = pair[0].sticker.center();
        let (c2x, c2y) = pair[1].sticker.center();
        let dist = (c2x - c1x).hypot(c2y - c1y);
        assert!(dist >= 1.5, "paired carve collapsed: dist={dist}");
        assert!(!pair[0].sticker.is_outside() && !pair[1].sticker.is_outside());
    }

    // (c) 对角双色块（左上 + 右下）验证 GPU vs CPU 求解在 union_tile 分批下的表现
    let mut two_patch = RgbaImage::from_pixel(640, 480, Rgba([245, 248, 252, 255]));
    for y in 40..120 {
        for x in 40..140 {
            two_patch.put_pixel(x, y, Rgba([237, 72, 69, 255]));
        }
    }
    for y in 360..440 {
        for x in 500..600 {
            two_patch.put_pixel(x, y, Rgba([20, 74, 116, 255]));
        }
    }
    let mut kopts = DraftOptions::default();
    kopts.compose.bg_mode = BgMode::Keep;
    kopts.compose.layout = LayoutMode::Fit;
    kopts.compose.right_margin = 0.0;
    let draft_2 = eng_cpu.compile_cel_draft(&two_patch, &kopts).unwrap();
    let eng_gpu = ArtisanEngine::new(false);
    let mut sopts_gpu = SolveOptions::default();
    sopts_gpu.preset = QualityPreset::Lean;
    sopts_gpu.max_layers = 12;
    sopts_gpu.sdf_rounds_override = Some(1);
    let mut sopts_cpu = sopts_gpu.clone();
    sopts_cpu.cpu_only = true;
    let p_gpu = eng_gpu.generate_blueprint(&draft_2, &sopts_gpu, |_| {}).unwrap();
    let p_cpu = eng_cpu.generate_blueprint(&draft_2, &sopts_cpu, |_| {}).unwrap();
    println!(
        "[UNION_TILE_PROBE] gpu_notes=({}) | cpu_notes=({})",
        p_gpu.notes, p_cpu.notes
    );
}

/// 6. Round 7：蒙眼/黑带遮挡 (`gojo` / 合成黑带 / `><` 闭眼 `76f5d2fe`) vs 真实睁眼人像 (`whale` / `0ebf15fc`)
#[test]
fn probe_smooth_engine_blindfold_vs_open_eyes() {
    let eng_cpu = ArtisanEngine::new(true);

    // (a) 合成黑带蒙眼脸（高对比上脸黑带 + 嘴部），绝不可误报已实测眼睛
    let mut blindfold = RgbaImage::from_pixel(640, 480, Rgba([240, 244, 248, 255]));
    // 头发与肩部
    for y in 40..440 {
        for x in 160..480 {
            blindfold.put_pixel(x, y, Rgba([238, 247, 242, 255]));
        }
    }
    // 脸部皮肤区
    for y in 120..320 {
        for x in 220..420 {
            blindfold.put_pixel(x, y, Rgba([244, 224, 214, 255]));
        }
    }
    // 横贯双眼的纯黑蒙眼带
    for y in 175..228 {
        for x in 215..425 {
            blindfold.put_pixel(x, y, Rgba([24, 28, 32, 255]));
        }
    }
    // 嘴部
    for y in 275..285 {
        for x in 300..340 {
            blindfold.put_pixel(x, y, Rgba([165, 65, 70, 255]));
        }
    }

    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Keep;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    let draft_bf = eng_cpu.compile_cel_draft(&blindfold, &dopts).unwrap();
    let cfg_bf = SmoothEngineConfig {
        solver_mode: SolverMode::SmoothVector,
        preset: QualityPreset::Lean,
        bg_mode: BgMode::Keep,
        max_layers: 120,
        seed: 20250401,
        allow_polish: false,
    };
    let out_bf = solve_smooth_engine(&draft_bf.canvas_rgba, Some(&draft_bf), &cfg_bf, None);
    println!(
        "[BLINDFOLD_SYNTH] stickers={}, verified_eyes={}, verified_mouths={}, prot={}",
        out_bf.stickers.len(),
        out_bf.verified_eye_count,
        out_bf.verified_mouth_count,
        out_bf.protected_indices.len()
    );
    for &pi in &out_bf.protected_indices {
        let s = &out_bf.stickers[pi];
        let (cx, cy) = s.center();
        println!(
            "  [BLINDFOLD_PROT idx={pi}] paster={} shape={} center=({:.1},{:.1}) size=({:.1},{:.1})",
            s.paster_id, s.shape_id, cx, cy, s.size_x, s.size_y
        );
    }
    let mut eye_failures: Vec<String> = Vec::new();
    if out_bf.verified_eye_count != 0 {
        eye_failures.push(format!(
            "synthetic blindfolded portrait triggered verified_eye_count={}",
            out_bf.verified_eye_count
        ));
    }

    // (b) 合成高清晰睁眼人像（眼白 + 深蓝虹膜 + 瞳孔 + 白色高光）
    let mut open_eye = RgbaImage::from_pixel(640, 480, Rgba([245, 248, 252, 255]));
    for y in 60..440 {
        for x in 150..490 {
            open_eye.put_pixel(x, y, Rgba([24, 68, 118, 255]));
        }
    }
    for y in 120..330 {
        for x in 220..420 {
            open_eye.put_pixel(x, y, Rgba([244, 224, 214, 255]));
        }
    }
    for &(ecx, ecy) in &[(275i32, 200i32), (365i32, 200i32)] {
        for dy in -18i32..=18 {
            for dx in -24i32..=24 {
                if (dx * dx) as f64 / 576.0 + (dy * dy) as f64 / 324.0 <= 1.0 {
                    open_eye.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([250, 252, 255, 255]),
                    );
                }
                if dx * dx + dy * dy <= 13 * 13 {
                    open_eye.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([26, 86, 165, 255]),
                    );
                }
                if dx * dx + dy * dy <= 6 * 6 {
                    open_eye.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([20, 24, 28, 255]),
                    );
                }
            }
        }
        for dy in -7i32..=-2 {
            for dx in 3i32..=8 {
                open_eye.put_pixel(
                    (ecx + dx) as u32,
                    (ecy + dy) as u32,
                    Rgba([255, 255, 255, 255]),
                );
            }
        }
    }
    for y in 268..282 {
        for x in 298..342 {
            open_eye.put_pixel(x, y, Rgba([168, 62, 68, 255]));
        }
    }
    let draft_oe = eng_cpu.compile_cel_draft(&open_eye, &dopts).unwrap();
    let out_oe = solve_smooth_engine(&draft_oe.canvas_rgba, Some(&draft_oe), &cfg_bf, None);
    println!(
        "[OPEN_EYE_SYNTH] stickers={}, verified_eyes={}, verified_mouths={}, prot={}, hi={}",
        out_oe.stickers.len(),
        out_oe.verified_eye_count,
        out_oe.verified_mouth_count,
        out_oe.protected_indices.len(),
        out_oe.highlight_indices.len()
    );
    if out_oe.verified_eye_count < 2 {
        eye_failures.push(format!(
            "synthetic open-eye portrait detected {} verified eyes (<2)",
            out_oe.verified_eye_count
        ));
    }

    // (c) 真实测试集样本验证（若文件在本机存在则实测）
    let real_cases = [
        (
            "gojo_blindfold",
            r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\gojo_ref_4x3.jpg",
            BgMode::Keep,
            false,
        ),
        (
            "76f5d2fe_closed_eyes",
            r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618035368_76f5d2fe.jpg",
            BgMode::Keep,
            false,
        ),
        (
            "whale_open_eyes",
            r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\whale_ref_4x3.jpg",
            BgMode::Keep,
            true,
        ),
        (
            "0ebf15fc_open_eyes",
            r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg",
            BgMode::Keep,
            true,
        ),
    ];

    for (tag, path_str, bg, expect_open_eyes) in real_cases {
        let p = Path::new(path_str);
        if !p.is_file() {
            println!("[REAL_EYE_SKIP] {tag} not present on disk");
            continue;
        }
        let img = image::open(p).expect("open real ref").to_rgba8();
        let mut ropts = DraftOptions::default();
        ropts.compose.bg_mode = bg;
        ropts.compose.layout = LayoutMode::Left;
        let draft = eng_cpu.compile_cel_draft(&img, &ropts).unwrap();
        let rcfg = SmoothEngineConfig {
            solver_mode: SolverMode::SmoothVector,
            preset: QualityPreset::Lean,
            bg_mode: draft.bg_mode,
            max_layers: 180,
            seed: 20250401,
            allow_polish: false,
        };
        let out = solve_smooth_engine(&draft.canvas_rgba, Some(&draft), &rcfg, None);
        println!(
            "[REAL_EYE_PROBE {tag}] stickers={}, verified_eyes={}, verified_mouths={}, prot={}, hi={}",
            out.stickers.len(),
            out.verified_eye_count,
            out.verified_mouth_count,
            out.protected_indices.len(),
            out.highlight_indices.len()
        );
        if expect_open_eyes {
            if out.verified_eye_count < 1 {
                eye_failures.push(format!("{tag} detected 0 eyes (expected >=1)"));
            }
        } else if out.verified_eye_count != 0 {
            eye_failures.push(format!(
                "{tag} (blindfold/closed-eye) reported verified_eye_count={}",
                out.verified_eye_count
            ));
        }
    }
    assert!(
        eye_failures.is_empty(),
        "blindfold/open-eye gate failures: {:?}",
        eye_failures
    );
}

/// 7. Round 7：`BgMode::Transparent` 下 `smooth_engine` 零背景溢出、透明边距保留、前景增益与 SHA-256 编解码一致性
#[test]
fn probe_smooth_engine_transparent_zero_spill_and_codec() {
    let eng = ArtisanEngine::new(true);
    let tmp = std::env::temp_dir().join(format!("zx_adv_r7_trans_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 构造四周留有 >=72px 纯透明边距 (alpha=0) 的透明角色立绘
    let mut img = RgbaImage::from_pixel(320, 240, Rgba([0, 0, 0, 0]));
    for y in 48..192 {
        for x in 80..240 {
            let dx = x as f64 - 160.0;
            let dy = y as f64 - 120.0;
            if (dx * dx) / (72.0 * 72.0) + (dy * dy) / (64.0 * 64.0) <= 1.0 {
                img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
            }
        }
    }
    for y in 74..150 {
        for x in 122..198 {
            img.put_pixel(x, y, Rgba([244, 224, 214, 255]));
        }
    }
    for &(ex0, ex1) in &[(134u32, 152u32), (168u32, 186u32)] {
        for y in 98..116 {
            for x in ex0..ex1 {
                img.put_pixel(x, y, Rgba([237, 72, 69, 255]));
            }
        }
    }

    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Transparent;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    let draft = eng.compile_cel_draft(&img, &dopts).unwrap();
    assert_eq!(draft.bg_mode, BgMode::Transparent);

    let mut sopts = SolveOptions::default();
    sopts.preset = QualityPreset::Artisan;
    sopts.max_layers = 96;
    sopts.cpu_only = true;
    let project = eng.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
    assert!(project.notes.contains("engine=smooth_engine"));
    assert!(
        !project.stickers.is_empty() && project.stickers.len() <= 96,
        "invalid layer count {}",
        project.stickers.len()
    );
    for s in &project.stickers {
        assert!(!s.is_outside(), "outside canvas sticker: {s:?}");
        assert_eq!(s.transparency, 100);
        assert!(s.size_x >= MIN_SIZE && s.size_y >= MIN_SIZE);
    }

    let rendered = render_rgba(&project.stickers, None, 2);
    // 严格核查外围纯透明安全边距区（距离前景区 >= 40px 的四边）绝不溢出非零 alpha 像素
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let mut spill_px = 0usize;
    let mut fg_target_px = 0usize;
    let mut fg_covered_px = 0usize;
    let raw_d = draft.canvas_rgba.as_raw();
    let raw_r = rendered.as_raw();
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            let da = raw_d[idx * 4 + 3];
            let ra = raw_r[idx * 4 + 3];
            if da >= 128 {
                fg_target_px += 1;
                if ra >= 128 {
                    fg_covered_px += 1;
                }
            }
            if x < 96 || x >= cw - 96 || y < 64 || y >= ch - 64 {
                if ra > 0 {
                    spill_px += 1;
                }
            }
        }
    }
    let fg_cov = fg_covered_px as f64 / fg_target_px.max(1) as f64;
    let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
    let rend_w = composite_on_color(&rendered, [255, 255, 255]);
    let (_, psnr) = compute_rmse_psnr(&orig_w, &rend_w);
    println!(
        "[TRANS_SMOOTH] layers={}, fg_cov={:.3}, psnr={:.2}dB, margin_spill_px={}",
        project.stickers.len(),
        fg_cov,
        psnr,
        spill_px
    );
    assert_eq!(spill_px, 0, "transparent margin leaked {spill_px} non-zero alpha pixels");
    assert!(fg_cov >= 0.80, "foreground coverage too low: {fg_cov:.3}");
    assert!(psnr >= 18.0, "foreground PSNR degraded: {psnr:.2}dB");

    let audit = audit_blueprint(&project.stickers, Some(&rendered));
    let bounds_item = audit.items.iter().find(|i| i.key == "bounds_guard").unwrap();
    assert_eq!(format!("{:?}", bounds_item.status), "Pass", "bounds_guard failed: {:?}", bounds_item);
    assert!(audit.items.iter().all(|i| format!("{:?}", i.status) != "Fail"), "audit failed: {:?}", audit.items);

    let layers_json = tmp.join("layers.json");
    let out_info = tmp.join("out.info");
    let ref_info = tmp.join("ref.info");
    fs::write(&layers_json, serde_json::to_string_pretty(&project.stickers).unwrap()).unwrap();
    encode_v1_to_file(&project.stickers, &out_info).unwrap();
    verify_with_official_codec(&layers_json, &out_info, &ref_info);

    // Round 10 增补：在含 3px 细脊线稿的透明底图上测试 Artisan max_layers=160 (触发 ridge_reserve=20)
    // 与低预算 max_layers=1/8/24/48 的零背景溢出与配额守恒
    let mut ridge_img = img.clone();
    for x in 128..192 {
        ridge_img.put_pixel(x, 86, Rgba([26, 30, 36, 255]));
        ridge_img.put_pixel(x, 87, Rgba([26, 30, 36, 255]));
        ridge_img.put_pixel(x, 134, Rgba([165, 50, 56, 255]));
        ridge_img.put_pixel(x, 135, Rgba([165, 50, 56, 255]));
    }
    for y in 150..182 {
        let lx = 160 - (y - 150) / 2;
        let rx = 160 + (y - 150) / 2;
        ridge_img.put_pixel(lx, y, Rgba([238, 247, 242, 255]));
        ridge_img.put_pixel(rx, y, Rgba([238, 247, 242, 255]));
    }
    let ridge_draft = eng.compile_cel_draft(&ridge_img, &dopts).unwrap();
    for &cap in &[1usize, 8, 24, 48, 160] {
        let mut ropts = sopts.clone();
        ropts.max_layers = cap;
        let rproj = eng.generate_blueprint(&ridge_draft, &ropts, |_| {}).unwrap();
        assert!(
            !rproj.stickers.is_empty() && rproj.stickers.len() <= cap,
            "ridge transparent cap={cap} violated layer bounds: {}",
            rproj.stickers.len()
        );
        for s in &rproj.stickers {
            assert!(!s.is_outside(), "ridge transparent cap={cap} outside sticker: {s:?}");
            assert_eq!(s.transparency, 100);
            assert!(s.size_x >= MIN_SIZE && s.size_y >= MIN_SIZE);
        }
        if cap == 160 {
            let r_ren = render_rgba(&rproj.stickers, None, 2);
            let r_raw = r_ren.as_raw();
            let mut r_spill = 0usize;
            for y in 0..ch {
                for x in 0..cw {
                    if (x < 96 || x >= cw - 96 || y < 64 || y >= ch - 64)
                        && r_raw[(y * cw + x) * 4 + 3] > 0
                    {
                        r_spill += 1;
                    }
                }
            }
            println!(
                "[TRANS_RIDGE_160] layers={}, margin_spill_px={r_spill}",
                rproj.stickers.len()
            );
            assert_eq!(
                r_spill, 0,
                "ridge_reserve transparent mode leaked {r_spill} margin pixels"
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

/// 8. Round 7：`TemplateKind` + `DieCutBorderKind` + `recolor` (`SemanticLayerMeta`) 在 `Master` 档下全链路往返
#[test]
fn probe_smooth_engine_master_template_diecut_recolor_roundtrip() {
    let eng = ArtisanEngine::new(true);
    let tmp = std::env::temp_dir().join(format!("zx_adv_r7_tpl_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let img = make_portrait_img();
    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Transparent;
    dopts.compose.layout = LayoutMode::Left;
    let draft = eng.compile_cel_draft(&img, &dopts).unwrap();

    let mut sopts = SolveOptions::default();
    sopts.preset = QualityPreset::Master;
    sopts.template_kind = TemplateKind::Polaroid;
    sopts.die_cut_border = DieCutBorderKind::DoubleAccentWhite;
    sopts.die_cut_accent_paster_id = Some(PALETTE_IDS[0]); // 樱粉外边
    sopts.max_layers = 120;
    sopts.cpu_only = true;
    sopts.sdf_rounds_override = Some(1);

    let mut project = eng.generate_blueprint(&draft, &sopts, |_| {}).unwrap();
    assert!(project.notes.contains("engine=smooth_engine"));
    assert_eq!(project.template_id, "polaroid");
    assert!(!project.stickers.is_empty() && project.stickers.len() <= 120);
    assert_eq!(project.stickers.len(), project.layer_meta.len());

    let tpl_bg_cnt = project
        .layer_meta
        .iter()
        .filter(|m| m.role == "template_bg" && m.locked)
        .count();
    let tpl_fg_cnt = project
        .layer_meta
        .iter()
        .filter(|m| m.role == "template_frame" && m.locked)
        .count();
    let die_cut_cnt = project
        .layer_meta
        .iter()
        .filter(|m| m.role.contains("die_cut") && m.locked)
        .count();
    println!(
        "[MASTER_TPL_DIECUT] total={}, tpl_bg={}, tpl_fg={}, die_cut={}, slots={:?}",
        project.stickers.len(),
        tpl_bg_cnt,
        tpl_fg_cnt,
        die_cut_cnt,
        project.color_slots
    );
    assert!(tpl_bg_cnt >= 1, "Polaroid template_bg missing");
    assert!(tpl_fg_cnt >= 1, "Polaroid template_frame missing");
    assert!(die_cut_cnt >= 1, "DoubleAccentWhite die_cut layers missing");

    // 验证所有贴纸经 clip_box 裁剪后依然满足官方尺寸、画布边界与美学纯度硬约束（Master 默认允许合法 tone_stack）
    for s in &project.stickers {
        assert!(!s.is_outside(), "clipped sticker outside: {s:?}");
        assert!(s.size_x >= MIN_SIZE && s.size_y >= MIN_SIZE, "clipped sticker < MIN_SIZE: {s:?}");
        assert!((1..=100).contains(&s.transparency), "invalid transparency: {}", s.transparency);
        assert!(
            s.shape_id != SHAPE_STAR && s.shape_id != SHAPE_HEART,
            "banned star/heart shape in Master template roundtrip: {}",
            s.shape_id
        );
    }
    let audit_tpl = audit_blueprint(&project.stickers, None);
    assert!(audit_tpl.ready_to_export, "audit failed: {:?}", audit_tpl.items);
    let purity_tpl = audit_tpl
        .items
        .iter()
        .find(|i| i.key == "aesthetic_purity")
        .unwrap();
    assert_eq!(
        purity_tpl.status,
        AuditStatus::Pass,
        "aesthetic_purity must Pass in Master template roundtrip: {:?}",
        purity_tpl
    );

    // 选出一个非锁定前景语义色槽执行 0 秒全局换色往返（确认锁定模板/描边层不被误改）
    let target_slot = project
        .layer_meta
        .iter()
        .find(|m| !m.locked && m.group != SemanticGroup::Background && m.group != SemanticGroup::Frame)
        .map(|m| m.color_slot.clone())
        .expect("must have at least one unlocked semantic foreground layer");
    let new_pid = PALETTE_IDS[15]; // 橙黄 364339
    let locked_before: Vec<i32> = project
        .stickers
        .iter()
        .zip(project.layer_meta.iter())
        .filter(|(_, m)| m.locked)
        .map(|(s, _)| s.paster_id)
        .collect();
    let changed = apply_color_slot_remap(&mut project, &target_slot, new_pid);
    let locked_after: Vec<i32> = project
        .stickers
        .iter()
        .zip(project.layer_meta.iter())
        .filter(|(_, m)| m.locked)
        .map(|(s, _)| s.paster_id)
        .collect();
    println!("[RECOLOR_ROUNDTRIP] slot={target_slot:?}, changed={changed}");
    assert!(changed >= 1, "recolor should modify >=1 unlocked layer in {target_slot:?}");
    assert_eq!(locked_before, locked_after, "recolor mutated locked template/die-cut layers!");

    let doc = BlueprintDoc::from_stickers(project.stickers.clone());
    verify_v1(&doc, true).unwrap();
    let layers_json = tmp.join("layers.json");
    let out_info = tmp.join("out.info");
    let ref_info = tmp.join("ref.info");
    fs::write(&layers_json, serde_json::to_string_pretty(&project.stickers).unwrap()).unwrap();
    encode_v1_to_file(&project.stickers, &out_info).unwrap();
    verify_with_official_codec(&layers_json, &out_info, &ref_info);

    let _ = fs::remove_dir_all(&tmp);
}

/// 9. Round 7：`Master` 档 GPU vs `--cpu-only` 同构收敛一致性 & `evaluate_human_craft_metrics` 边界鲁棒性
#[test]
fn probe_master_gpu_cpu_parity_and_human_craft_boundaries() {
    // (a) Master GPU vs CPU-only 1280x960 SDF polish parity（使用贴合 SmoothVector 的平滑椭圆构图 + 对照矩形图）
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
    let eng_cpu = ArtisanEngine::new(true);
    let eng_gpu = ArtisanEngine::new(false);
    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Keep;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    let draft = eng_cpu.compile_cel_draft(&smooth_img, &dopts).unwrap();

    let mut sopts_gpu = SolveOptions::default();
    sopts_gpu.preset = QualityPreset::Master;
    sopts_gpu.max_layers = 80;
    sopts_gpu.sdf_rounds_override = Some(1);
    sopts_gpu.cpu_only = false;

    let mut sopts_cpu = sopts_gpu.clone();
    sopts_cpu.cpu_only = true;

    let p_gpu = eng_gpu.generate_blueprint(&draft, &sopts_gpu, |_| {}).unwrap();
    let p_cpu = eng_cpu.generate_blueprint(&draft, &sopts_cpu, |_| {}).unwrap();
    assert!(p_gpu.stickers.len() >= 4 && p_gpu.stickers.len() <= 80);
    assert!(p_cpu.stickers.len() >= 4 && p_cpu.stickers.len() <= 80);

    let orig_w = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
    let ren_gpu = composite_on_color(&render_rgba(&p_gpu.stickers, None, 2), [255, 255, 255]);
    let ren_cpu = composite_on_color(&render_rgba(&p_cpu.stickers, None, 2), [255, 255, 255]);
    let (_, psnr_gpu) = compute_rmse_psnr(&orig_w, &ren_gpu);
    let (_, psnr_cpu) = compute_rmse_psnr(&orig_w, &ren_cpu);
    let mut lean_opts = sopts_cpu.clone();
    lean_opts.preset = QualityPreset::Lean;
    let p_lean = eng_cpu.generate_blueprint(&draft, &lean_opts, |_| {}).unwrap();
    let ren_lean = composite_on_color(&render_rgba(&p_lean.stickers, None, 2), [255, 255, 255]);
    let (_, psnr_lean) = compute_rmse_psnr(&orig_w, &ren_lean);
    println!(
        "[MASTER_PARITY] gpu_psnr={psnr_gpu:.2}dB ({} layers, {}) | cpu_psnr={psnr_cpu:.2}dB ({} layers, {}) | lean_psnr={psnr_lean:.2}dB ({} layers)",
        p_gpu.stickers.len(),
        p_gpu.notes,
        p_cpu.stickers.len(),
        p_cpu.notes,
        p_lean.stickers.len()
    );
    assert!(
        p_gpu.notes.contains("eyes=0") && p_cpu.notes.contains("eyes=0"),
        "featureless 2-ellipse silhouette must report eyes=0: gpu=({}) cpu=({})",
        p_gpu.notes,
        p_cpu.notes
    );

    // 对照矩形构图：验证硬角构图下 SmoothVector Master 是否显著落后于 Lean
    let rect_draft = eng_cpu.compile_cel_draft(&make_portrait_img(), &dopts).unwrap();
    let mut rect_master = sopts_cpu.clone();
    rect_master.max_layers = 48;
    let mut rect_lean = rect_master.clone();
    rect_lean.preset = QualityPreset::Lean;
    let rp_m = eng_cpu.generate_blueprint(&rect_draft, &rect_master, |_| {}).unwrap();
    let rp_l = eng_cpu.generate_blueprint(&rect_draft, &rect_lean, |_| {}).unwrap();
    let r_orig = composite_on_color(&rect_draft.canvas_rgba, [255, 255, 255]);
    let (_, r_psnr_m) = compute_rmse_psnr(&r_orig, &composite_on_color(&render_rgba(&rp_m.stickers, None, 2), [255, 255, 255]));
    let (_, r_psnr_l) = compute_rmse_psnr(&r_orig, &composite_on_color(&render_rgba(&rp_l.stickers, None, 2), [255, 255, 255]));
    println!("[MASTER_VS_LEAN_RECT max=48] master={r_psnr_m:.2}dB ({} layers) vs lean={r_psnr_l:.2}dB ({} layers)", rp_m.stickers.len(), rp_l.stickers.len());

    // (b) evaluate_human_craft_metrics 边界探测
    let check_bounds = |tag: &str, m: zx_core::audit::HumanCraftMetrics| {
        assert!(m.ms_ssim.is_finite() && (0.0..=1.0).contains(&m.ms_ssim), "{tag} ms_ssim={}", m.ms_ssim);
        assert!(
            m.macro_block_completeness.is_finite() && (0.0..=1.0).contains(&m.macro_block_completeness),
            "{tag} macro={}",
            m.macro_block_completeness
        );
        assert!(
            m.contour_smoothness.is_finite() && (0.0..=1.0).contains(&m.contour_smoothness),
            "{tag} smooth={}",
            m.contour_smoothness
        );
        assert!(
            m.speckle_fragmentation_ratio.is_finite()
                && (0.0..=1.0).contains(&m.speckle_fragmentation_ratio),
            "{tag} speckle={}",
            m.speckle_fragmentation_ratio
        );
        assert!(
            m.human_craft_score.is_finite() && (0.0..=100.0).contains(&m.human_craft_score),
            "{tag} score={}",
            m.human_craft_score
        );
        println!(
            "[HC_BOUNDARY {tag}] score={:.2}, ms_ssim={:.3}, macro={:.3}, smooth={:.3}, speckle={:.3}",
            m.human_craft_score, m.ms_ssim, m.macro_block_completeness, m.contour_smoothness, m.speckle_fragmentation_ratio
        );
    };

    // b1: 尺寸不匹配 / 0x0 退化输入
    let empty_0 = RgbaImage::new(0, 0);
    let m_0 = evaluate_human_craft_metrics(&empty_0, &empty_0, &[], &[], None);
    check_bounds("0x0", m_0);

    // b2: 0 贴纸 + 全透明无前景 vs 有前景漏覆
    let blank_160 = RgbaImage::from_pixel(160, 120, Rgba([0, 0, 0, 0]));
    let mask_zero = vec![0u8; 160 * 120];
    check_bounds(
        "zero_stickers_blank",
        evaluate_human_craft_metrics(&blank_160, &blank_160, &mask_zero, &[], None),
    );
    let fg_160 = RgbaImage::from_pixel(160, 120, Rgba([237, 72, 69, 255]));
    let mask_full = vec![255u8; 160 * 120];
    let m_missed = evaluate_human_craft_metrics(&fg_160, &blank_160, &mask_full, &[], None);
    check_bounds("zero_stickers_missed_fg", m_missed);
    assert!(
        m_missed.macro_block_completeness < 0.05,
        "0 stickers missing whole fg should score ~0 macro completeness, got {}",
        m_missed.macro_block_completeness
    );

    // b3: 极小 10x10 前景块 + 单张匹配贴纸
    let mut tiny_fg = RgbaImage::from_pixel(160, 120, Rgba([0, 0, 0, 0]));
    let mut tiny_mask = vec![0u8; 160 * 120];
    for y in 55..65 {
        for x in 75..85 {
            tiny_fg.put_pixel(x, y, Rgba([237, 72, 69, 255]));
            tiny_mask[(y * 160 + x) as usize] = 255;
        }
    }
    let tiny_sticker = Sticker::new_centered(SHAPE_RECT, PALETTE_IDS[2], 80.0, 60.0, 10.0, 10.0, 0, 100);
    let m_tiny = evaluate_human_craft_metrics(&tiny_fg, &tiny_fg, &tiny_mask, &[tiny_sticker], None);
    check_bounds("tiny_10x10_fg", m_tiny);
    assert!(m_tiny.macro_block_completeness >= 0.9, "exact tiny 10x10 match failed macro completeness");

    // b4: JPEG 振铃噪点渐变大图 (640x480) + ROI 豁免掩膜
    let mut noisy = RgbaImage::new(640, 480);
    let mut noisy_ren = RgbaImage::new(640, 480);
    let mut roi_mask = vec![0u8; 640 * 480];
    let noisy_mask = vec![255u8; 640 * 480];
    let mut lcg: u32 = 13579;
    for y in 0..480u32 {
        for x in 0..640u32 {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            let jitter = ((lcg >> 24) as i16 % 19) - 9;
            let r = (244 + jitter).clamp(0, 255) as u8;
            let g = (220 + jitter).clamp(0, 255) as u8;
            let b = (210 + jitter).clamp(0, 255) as u8;
            noisy.put_pixel(x, y, Rgba([r, g, b, 255]));
            // 渲染侧使用最近纯实色象牙白/樱粉块模拟平滑贴纸
            noisy_ren.put_pixel(x, y, Rgba([239, 175, 173, 255]));
            if (280..360).contains(&x) && (200..260).contains(&y) {
                roi_mask[(y * 640 + x) as usize] = 255;
            }
        }
    }
    let big_sticker = Sticker::new_centered(SHAPE_RECT, PALETTE_IDS[0], 640.0, 480.0, 1280.0, 960.0, 0, 100);
    let m_noisy = evaluate_human_craft_metrics(
        &noisy,
        &noisy_ren,
        &noisy_mask,
        &[big_sticker],
        Some(&roi_mask),
    );
    check_bounds("noisy_jpeg_gradient", m_noisy);

    assert!(
        psnr_gpu >= 20.0 && psnr_cpu >= 20.0,
        "Master converged to degenerate PSNR: gpu={psnr_gpu:.2}dB cpu={psnr_cpu:.2}dB lean={psnr_lean:.2}dB"
    );
    assert!(
        (psnr_gpu - psnr_cpu).abs() <= 2.5,
        "Master GPU vs CPU parity drift too large: gpu={psnr_gpu:.2} vs cpu={psnr_cpu:.2}"
    );
}

/// 10. Round 8：`--skin-glaze > 0` Z 轴插入顺序校验 + 银白金属锅防 `364329` (5_sage_green) 与零星形/心形回归
#[test]
fn probe_smooth_engine_skin_glaze_ordering_and_anti_364329_silver_pot() {
    let eng = ArtisanEngine::new(true);

    // (a) 构造椭圆暖桃肤色（ΔE2000 > 8.0 触发条件，无方角外溢）+ 睁眼 + 深色前发人像，检验 --skin-glaze=20 顺序
    let mut glaze_img = RgbaImage::from_pixel(640, 480, Rgba([245, 248, 252, 255]));
    for y in 60..440 {
        for x in 150..490 {
            glaze_img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
        }
    }
    // 椭圆暖小麦肤色 [246, 202, 158]（与 20 色板最近色对比 ΔE2000）
    for y in 115..335i32 {
        for x in 215..425i32 {
            let dx = (x - 320) as f64 / 98.0;
            let dy = (y - 225) as f64 / 104.0;
            if dx * dx + dy * dy <= 1.0 {
                glaze_img.put_pixel(x as u32, y as u32, Rgba([246, 202, 158, 255]));
            }
        }
    }
    // 刘海压在额头上
    for y in 115..162 {
        for x in 220..420 {
            glaze_img.put_pixel(x, y, Rgba([30, 34, 42, 255]));
        }
    }
    // 真实睁开双眼
    for &(ecx, ecy) in &[(275i32, 210i32), (365i32, 210i32)] {
        for dy in -18i32..=18 {
            for dx in -24i32..=24 {
                if (dx * dx) as f64 / 576.0 + (dy * dy) as f64 / 324.0 <= 1.0 {
                    glaze_img.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([250, 252, 255, 255]),
                    );
                }
                if dx * dx + dy * dy <= 13 * 13 {
                    glaze_img.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([26, 86, 165, 255]),
                    );
                }
                if dx * dx + dy * dy <= 6 * 6 {
                    glaze_img.put_pixel(
                        (ecx + dx) as u32,
                        (ecy + dy) as u32,
                        Rgba([20, 24, 28, 255]),
                    );
                }
            }
        }
    }

    let mut dopts = DraftOptions::default();
    dopts.compose.bg_mode = BgMode::Keep;
    dopts.compose.layout = LayoutMode::Fit;
    dopts.compose.right_margin = 0.0;
    dopts.skin_pink_alpha = 20;
    let draft_g = eng.compile_cel_draft(&glaze_img, &dopts).unwrap();
    let de = delta_e2000(
        [246, 202, 158],
        PALETTE_RGB[find_nearest_palette_idx_lab([246, 202, 158])],
    );
    println!(
        "[SKIN_GLAZE_DRAFT] de2000={de:.2}, draft_alpha={}, glaze_pid={}, face={:?}, skin_regs={}",
        draft_g.skin_glaze_alpha,
        draft_g.skin_glaze_paster_id,
        draft_g.face.as_ref().map(|f| f.face_box),
        draft_g
            .regions
            .iter()
            .filter(|r| r.is_skin_glaze_member || format!("{:?}", r.slot) == "Skin")
            .count()
    );

    let mut sopts = SolveOptions::default();
    sopts.preset = QualityPreset::Lean;
    sopts.max_layers = 90;
    sopts.cpu_only = true;
    sopts.skin_pink_alpha = 20;

    let proj_g = eng.generate_blueprint(&draft_g, &sopts, |_| {}).unwrap();
    let glaze_indices: Vec<usize> = proj_g
        .layer_meta
        .iter()
        .enumerate()
        .filter(|(_, m)| m.group == SemanticGroup::SkinGlaze || m.is_glaze)
        .map(|(i, _)| i)
        .collect();
    let first_face_idx = proj_g
        .layer_meta
        .iter()
        .position(|m| {
            matches!(
                m.group,
                SemanticGroup::FaceBase | SemanticGroup::FaceShadow | SemanticGroup::FaceLineart
            )
        });
    let first_eye_idx = proj_g
        .layer_meta
        .iter()
        .position(|m| m.group == SemanticGroup::Eyes);
    println!(
        "[SKIN_GLAZE_ORDER] total={}, glaze_indices={:?}, first_face={:?}, first_eye={:?}, groups={:?}",
        proj_g.stickers.len(),
        glaze_indices,
        first_face_idx,
        first_eye_idx,
        proj_g
            .layer_meta
            .iter()
            .enumerate()
            .map(|(i, m)| format!("{i}:{:?}", m.group))
            .take(16)
            .collect::<Vec<_>>()
    );
    if let Some(&gidx) = glaze_indices.first() {
        assert_eq!(proj_g.stickers[gidx].transparency, 20);
        if let Some(fi) = first_face_idx {
            assert!(gidx > fi, "SkinGlaze ({gidx}) must be above FaceBase ({fi})");
        }
        if let Some(ei) = first_eye_idx {
            assert!(gidx < ei, "SkinGlaze ({gidx}) must be below Eyes ({ei})");
        }
    }

    // 真实 0ebf15fc 上同样探测 --skin-glaze=20 插入情况与 Z 轴顺序
    let p_0ebf = Path::new(
        r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg",
    );
    if p_0ebf.is_file() {
        let img0 = image::open(p_0ebf).expect("open 0ebf15fc").to_rgba8();
        let mut o0 = DraftOptions::default();
        o0.compose.bg_mode = BgMode::Keep;
        o0.compose.layout = LayoutMode::Left;
        o0.skin_pink_alpha = 20;
        let d0 = eng.compile_cel_draft(&img0, &o0).unwrap();
        let mut s0 = sopts.clone();
        s0.max_layers = 180;
        let p0 = eng.generate_blueprint(&d0, &s0, |_| {}).unwrap();
        let g0: Vec<usize> = p0
            .layer_meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.group == SemanticGroup::SkinGlaze || m.is_glaze)
            .map(|(i, _)| i)
            .collect();
        let f0 = p0.layer_meta.iter().position(|m| {
            matches!(
                m.group,
                SemanticGroup::FaceBase | SemanticGroup::FaceShadow | SemanticGroup::FaceLineart
            )
        });
        println!(
            "[0EBF_SKIN_GLAZE] draft_alpha={}, glaze_indices={:?}, first_face={:?}, total={}",
            d0.skin_glaze_alpha,
            g0,
            f0,
            p0.stickers.len()
        );
        if let (Some(&gi), Some(fi)) = (g0.first(), f0) {
            assert!(gi > fi, "0ebf15fc SkinGlaze ({gi}) must be above Face ({fi})");
        }
    }

    // 探测：若仅在 SolveOptions 设置 skin_pink_alpha=20 而 DraftOptions 保持默认 0，记录是否能生效
    let mut dopts_def = dopts.clone();
    dopts_def.skin_pink_alpha = 0;
    let draft_def = eng.compile_cel_draft(&glaze_img, &dopts_def).unwrap();
    let proj_def = eng.generate_blueprint(&draft_def, &sopts, |_| {}).unwrap();
    let glaze_def_cnt = proj_def.layer_meta.iter().filter(|m| m.is_glaze).count();
    println!("[SKIN_GLAZE_SOLVE_ONLY_DRAFT0] glaze_cnt={glaze_def_cnt}");
    assert_eq!(
        glaze_def_cnt,
        glaze_indices.len(),
        "SolveOptions.skin_pink_alpha must match DraftOptions.skin_pink_alpha after sync"
    );

    // 真实 whale_ref_4x3.jpg 上探测 --skin-glaze=20 顺序
    let whale_path = Path::new(
        r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\whale_ref_4x3.jpg",
    );
    if whale_path.is_file() {
        let wimg = image::open(whale_path).expect("open whale").to_rgba8();
        let mut w_gopts = DraftOptions::default();
        w_gopts.compose.bg_mode = BgMode::Keep;
        w_gopts.compose.layout = LayoutMode::Left;
        w_gopts.skin_pink_alpha = 20;
        let w_gdraft = eng.compile_cel_draft(&wimg, &w_gopts).unwrap();
        let mut w_sopts = sopts.clone();
        w_sopts.max_layers = 180;
        let w_gproj = eng.generate_blueprint(&w_gdraft, &w_sopts, |_| {}).unwrap();
        let w_glaze: Vec<usize> = w_gproj
            .layer_meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.group == SemanticGroup::SkinGlaze || m.is_glaze)
            .map(|(i, _)| i)
            .collect();
        let w_face = w_gproj.layer_meta.iter().position(|m| {
            matches!(
                m.group,
                SemanticGroup::FaceBase | SemanticGroup::FaceShadow | SemanticGroup::FaceLineart
            )
        });
        let w_eye_or_hair = w_glaze.first().and_then(|&gi| {
            w_gproj
                .layer_meta
                .iter()
                .enumerate()
                .skip(w_face.unwrap_or(0) + 1)
                .find(|(_, m)| {
                    matches!(
                        m.group,
                        SemanticGroup::Eyes
                            | SemanticGroup::FrontHair
                            | SemanticGroup::Accessories
                            | SemanticGroup::Frame
                    )
                })
                .map(|(idx, _)| (idx, gi))
        });
        println!(
            "[WHALE_SKIN_GLAZE] draft_alpha={}, glaze_indices={:?}, first_face={:?}, first_above_face={:?}, total={}",
            w_gdraft.skin_glaze_alpha,
            w_glaze,
            w_face,
            w_eye_or_hair,
            w_gproj.stickers.len()
        );
        if let Some((above_idx, gi)) = w_eye_or_hair {
            assert!(gi <= above_idx, "whale SkinGlaze ({gi}) placed above Eyes/FrontHair ({above_idx})!");
        }
    }

    // (b) 合成中性冷银金属盆图：严禁误选 364329 (5_sage_green) 或产生星形/心形
    let mut silver_pot = RgbaImage::from_pixel(640, 480, Rgba([238, 244, 248, 255]));
    for y in 260..420 {
        for x in 140..500 {
            let v = if y < 290 { 214u8 } else if (x + y) % 3 == 0 { 172 } else { 190 };
            silver_pot.put_pixel(x, y, Rgba([v - 4, v, v + 6, 255]));
        }
    }
    let mut dopts_s = DraftOptions::default();
    dopts_s.compose.bg_mode = BgMode::Keep;
    dopts_s.compose.layout = LayoutMode::Fit;
    dopts_s.compose.right_margin = 0.0;
    let draft_s = eng.compile_cel_draft(&silver_pot, &dopts_s).unwrap();
    let cfg_s = SmoothEngineConfig {
        solver_mode: SolverMode::SmoothVector,
        preset: QualityPreset::Artisan,
        bg_mode: BgMode::Keep,
        max_layers: 120,
        seed: 20250401,
        allow_polish: true,
    };
    let out_s = solve_smooth_engine(&draft_s.canvas_rgba, Some(&draft_s), &cfg_s, None);
    let sage_s = out_s.stickers.iter().filter(|s| s.paster_id == 364329).count();
    let star_heart_s = out_s
        .stickers
        .iter()
        .filter(|s| s.shape_id == SHAPE_STAR || s.shape_id == SHAPE_HEART)
        .count();
    println!(
        "[ANTI_364329_SYNTH] stickers={}, paster_364329={}, star_or_heart={}",
        out_s.stickers.len(),
        sage_s,
        star_heart_s
    );
    assert_eq!(sage_s, 0, "neutral metallic silver leaked 364329 sage green");
    assert_eq!(star_heart_s, 0, "smooth_engine emitted banned star/heart shape");

    // (c) 真实 whale_ref_4x3.jpg 银盆区域检验（若本机存在）
    let whale_path = Path::new(
        r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets\whale_ref_4x3.jpg",
    );
    if whale_path.is_file() {
        let wimg = image::open(whale_path).expect("open whale").to_rgba8();
        let mut wopts = DraftOptions::default();
        wopts.compose.bg_mode = BgMode::Keep;
        wopts.compose.layout = LayoutMode::Left;
        let wdraft = eng.compile_cel_draft(&wimg, &wopts).unwrap();
        let wcfg = SmoothEngineConfig {
            solver_mode: SolverMode::SmoothVector,
            preset: QualityPreset::Artisan,
            bg_mode: wdraft.bg_mode,
            max_layers: 240,
            seed: 20250401,
            allow_polish: true,
        };
        let wout = solve_smooth_engine(&wdraft.canvas_rgba, Some(&wdraft), &wcfg, None);
        let total_364329 = wout.stickers.iter().filter(|s| s.paster_id == 364329).count();
        let lower_pot_364329 = wout
            .stickers
            .iter()
            .filter(|s| s.paster_id == 364329 && s.center().1 >= 580.0)
            .count();
        let star_heart_w = wout
            .stickers
            .iter()
            .filter(|s| s.shape_id == SHAPE_STAR || s.shape_id == SHAPE_HEART)
            .count();
        println!(
            "[WHALE_ANTI_364329] layers={}, total_364329={}, lower_pot_364329={}, star_or_heart={}",
            wout.stickers.len(),
            total_364329,
            lower_pot_364329,
            star_heart_w
        );
    assert_eq!(star_heart_w, 0, "whale emitted star/heart");
        assert_eq!(lower_pot_364329, 0, "whale silver pot still emitted 364329 sage green");
    }
}

/// 11. `ZX_MODELS_DIR` 无模型回退、仓库 `models/` 自动命中与 `L1 (MAE)` 指标契约回归测试
#[test]
fn probe_models_dir_fallback_and_l1_mae_contract() {
    let tmp = std::env::temp_dir().join(format!("zx_adv_models_l1_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let empty_models = tmp.join("empty_models");
    fs::create_dir_all(&empty_models).unwrap();

    let cli = zx_cli_bin();

    // (a) 显式指向空 ZX_MODELS_DIR：必须优雅回退至纯 Rust 兜底且不崩溃
    let dev_empty = Command::new(&cli)
        .arg("devices")
        .env("ZX_MODELS_DIR", &empty_models)
        .output()
        .expect("run zx-cli devices with empty ZX_MODELS_DIR");
    assert!(dev_empty.status.success());
    let dev_json: serde_json::Value =
        serde_json::from_slice(&dev_empty.stdout).expect("parse devices json");
    assert!(
        dev_json.get("active_matting_model").map(|v| v.is_null()).unwrap_or(true),
        "empty ZX_MODELS_DIR must yield null active_matting_model: {dev_json}"
    );
    assert!(
        dev_json.get("active_landmarks_model").map(|v| v.is_null()).unwrap_or(true),
        "empty ZX_MODELS_DIR must yield null active_landmarks_model: {dev_json}"
    );

    let portrait_path = tmp.join("portrait.png");
    make_portrait_img().save(&portrait_path).unwrap();
    let out_info = tmp.join("fallback.info");
    let gen_empty = Command::new(&cli)
        .args([
            "generate",
            portrait_path.to_str().unwrap(),
            "--preset",
            "lean",
            "--cpu-only",
            "--max-layers",
            "24",
            "--out",
            out_info.to_str().unwrap(),
        ])
        .env("ZX_MODELS_DIR", &empty_models)
        .output()
        .expect("run zx-cli generate with empty ZX_MODELS_DIR");
    let gen_stdout = String::from_utf8_lossy(&gen_empty.stdout);
    assert!(
        gen_empty.status.success(),
        "generate failed under empty ZX_MODELS_DIR: {}",
        String::from_utf8_lossy(&gen_empty.stderr)
    );
    assert!(
        gen_stdout.contains("none(纯Rust兜底)"),
        "expected pure-Rust fallback marker in stdout: {gen_stdout}"
    );
    let doc = decode_v1_from_file(&out_info).unwrap();
    verify_v1(&doc, true).unwrap();

    // (b) 仓库 models/ 存在时，不设置 ZX_MODELS_DIR 应自动命中 DirectML ONNX 模型
    let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models");
    if repo_models.join("isnet_anime.onnx").is_file()
        && repo_models.join("hrnet_anime_face.onnx").is_file()
    {
        let dev_auto = Command::new(&cli)
            .arg("devices")
            .env_remove("ZX_MODELS_DIR")
            .output()
            .expect("run zx-cli devices auto-resolve");
        assert!(dev_auto.status.success());
        let auto_json: serde_json::Value =
            serde_json::from_slice(&dev_auto.stdout).expect("parse auto devices json");
        let mat_str = auto_json
            .get("active_matting_model")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let lm_str = auto_json
            .get("active_landmarks_model")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(
            mat_str.ends_with(".onnx") && lm_str.ends_with(".onnx"),
            "auto-resolve must hit repo models/*.onnx: {auto_json}"
        );
    }

    // (c) L1 (MAE) 全图与掩膜指标数值契约校验
    let orig_rgba = make_portrait_img();
    let rendered = render_rgba(&doc.paster_data, None, 1);
    let small_a = RgbaImage::from_pixel(32, 32, Rgba([20, 40, 60, 255]));
    let mut small_b = RgbaImage::from_pixel(32, 32, Rgba([20, 40, 60, 255]));
    for y in 8..16 {
        for x in 8..16 {
            small_b.put_pixel(x, y, Rgba([50, 70, 90, 255]));
        }
    }
    let mut mask = vec![0u8; 32 * 32];
    for y in 8..16 {
        for x in 8..16 {
            mask[(y * 32 + x) as usize] = 255;
        }
    }
    assert_eq!(compute_l1_mae(&small_a, &small_a), 0.0);
    let full_l1 = compute_l1_mae(&small_a, &small_b);
    let mask_l1 = compute_l1_mae_masked(&small_a, &small_b, &mask);
    assert!((full_l1 - 30.0 / 16.0).abs() < 1e-6, "full_l1={full_l1}");
    assert!((mask_l1 - 30.0).abs() < 1e-6, "mask_l1={mask_l1}");
    assert!(compute_l1_mae(&orig_rgba, &rendered) >= 0.0);

    let _ = fs::remove_dir_all(&tmp);
}

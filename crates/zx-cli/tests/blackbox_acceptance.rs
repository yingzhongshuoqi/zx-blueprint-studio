use image::{Rgba, RgbaImage};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use zx_core::audit::{audit_blueprint, AuditStatus};
use zx_core::codec::{decode_v1_from_file, verify_v1};
use zx_core::palette::{
    BlueprintProject, ColorSlot, SemanticGroup, Sticker, CANVAS_H, CANVAS_W, SHAPE_ELLIPSE,
    SHAPE_HEART, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID,
    SHAPE_TRIANGLE,
};
use zx_core::renderer::{
    composite_on_color, compute_edge_f1, compute_l1_mae, compute_l1_mae_masked,
    compute_mean_delta_e2000, compute_rmse_psnr, compute_roi_rmse_psnr, compute_ssim, render_rgba,
};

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
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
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
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

fn build_synthetic_portrait(path: &Path) {
    let mut img = RgbaImage::from_pixel(320, 240, Rgba([255, 255, 255, 255]));
    // 深蓝发块
    for y in 28..212 {
        for x in 72..248 {
            img.put_pixel(x, y, Rgba([24, 68, 118, 255]));
        }
    }
    // 象牙肤色面部
    for y in 60..146 {
        for x in 116..204 {
            img.put_pixel(x, y, Rgba([242, 224, 218, 255]));
        }
    }
    // 蓝瞳双眼
    for y in 88..106 {
        for x in 134..152 {
            img.put_pixel(x, y, Rgba([28, 92, 180, 255]));
        }
        for x in 168..186 {
            img.put_pixel(x, y, Rgba([28, 92, 180, 255]));
        }
    }
    // 樱粉嘴唇
    for y in 122..130 {
        for x in 152..168 {
            img.put_pixel(x, y, Rgba([228, 128, 152, 255]));
        }
    }
    img.save(path).expect("save synthetic portrait");
}

fn run_official_verify_codec(layers_json: &Path, out_info: &Path) -> Option<(String, String)> {
    let script = Path::new(OFFICIAL_VERIFY_CODEC_JS);
    if !script.is_file() {
        return None;
    }
    let output = Command::new("node")
        .arg(script)
        .arg(layers_json)
        .arg(out_info)
        .output()
        .expect("execute node verify_codec.cjs");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "verify_codec.cjs failed: stdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stdout.contains("VERIFIED OK!"),
        "verify_codec.cjs missing VERIFIED OK!: {stdout}"
    );
    assert!(
        stdout.contains("Outside: 0"),
        "verify_codec.cjs reported non-zero Outside: {stdout}"
    );
    let bytes = fs::read(out_info).expect("read ref_verify.info");
    Some((sha256_hex(&bytes), stdout))
}

fn run_preset_mode_case_with_flags(
    cli: &Path,
    input_png: &Path,
    case_dir: &Path,
    preset: &str,
    mode: &str,
    max_layers_cap: Option<&str>,
    extra_args: &[&str],
    expect_all_opaque_100: bool,
) {
    let out_info = case_dir.join("out.info");
    let mut cmd = Command::new(cli);
    cmd.arg("generate")
        .arg(input_png)
        .arg("--preset")
        .arg(preset)
        .arg("--mode")
        .arg(mode)
        .arg("--template")
        .arg("transparent")
        .arg("--out")
        .arg(&out_info)
        .arg("--out-dir")
        .arg(case_dir);
    if let Some(cap) = max_layers_cap {
        cmd.arg("--max-layers").arg(cap);
    }
    for arg in extra_args {
        cmd.arg(arg);
    }

    let res = cmd.output().expect("run zx-cli generate");
    let stdout = String::from_utf8_lossy(&res.stdout);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        res.status.success(),
        "zx-cli generate failed for preset={preset} mode={mode} extra={extra_args:?}: stdout={stdout}\nstderr={stderr}"
    );
    assert!(out_info.is_file(), "missing .info output for {preset}/{mode}");

    let doc = decode_v1_from_file(&out_info).expect("decode generated .info");
    verify_v1(&doc, true).expect("verify_v1 failed");
    assert!(
        (1..=400).contains(&doc.paster_data.len()),
        "invalid layer count {} for {preset}/{mode}",
        doc.paster_data.len()
    );
    if let Some(cap) = max_layers_cap.and_then(|s| s.parse::<usize>().ok()) {
        assert!(
            doc.paster_data.len() <= cap,
            "layer count {} exceeded cap={cap} for {preset}/{mode}",
            doc.paster_data.len()
        );
    }
    assert!(
        doc.paster_data.iter().all(|s| (1..=100).contains(&s.transparency)),
        "invalid transparency range for {preset}/{mode}"
    );
    if expect_all_opaque_100 {
        assert!(
            doc.paster_data.iter().all(|s| s.transparency == 100),
            "expected all Transparency == 100 for {preset}/{mode} extra={extra_args:?}"
        );
    }

    let heart_count = doc
        .paster_data
        .iter()
        .filter(|s| s.shape_id == SHAPE_HEART)
        .count();
    assert_eq!(heart_count, 0, "heart_count != 0 for {preset}/{mode}");

    let audit = audit_blueprint(&doc.paster_data, None);
    assert_eq!(audit.outside_count, 0, "outside_count != 0 for {preset}/{mode}");
    assert_eq!(audit.star_count, 0, "star_count != 0 for {preset}/{mode}");
    assert!(
        audit.ready_to_export,
        "audit ready_to_export=false for {preset}/{mode}: {:?}",
        audit.items
    );
    let purity = audit
        .items
        .iter()
        .find(|i| i.key == "aesthetic_purity")
        .expect("missing aesthetic_purity audit item");
    assert_eq!(
        purity.status,
        AuditStatus::Pass,
        "aesthetic_purity not Pass for {preset}/{mode} extra={extra_args:?}: {:?}",
        purity
    );

    let layers_json = case_dir.join("layers.json");
    let ref_info = case_dir.join("ref_verify.info");
    if let Some((ref_sha, _)) = run_official_verify_codec(&layers_json, &ref_info) {
        let cli_bytes = fs::read(&out_info).expect("read out.info");
        let cli_sha = sha256_hex(&cli_bytes);
        assert_eq!(
            cli_sha, ref_sha,
            "SHA256 mismatch vs verify_codec.cjs for {preset}/{mode} extra={extra_args:?}"
        );
    }
}

fn run_preset_mode_case(
    cli: &Path,
    input_png: &Path,
    case_dir: &Path,
    preset: &str,
    mode: &str,
    max_layers_cap: Option<&str>,
) {
    let is_master_default = matches!(
        preset.to_ascii_lowercase().as_str(),
        "master" | "ultra"
    );
    run_preset_mode_case_with_flags(
        cli,
        input_png,
        case_dir,
        preset,
        mode,
        max_layers_cap,
        &[],
        !is_master_default,
    );
}

#[test]
fn test_presets_and_modes_blackbox_acceptance() {
    let tmp = std::env::temp_dir().join(format!(
        "zx_cli_blackbox_acceptance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");

    let input_png = tmp.join("synthetic.png");
    build_synthetic_portrait(&input_png);

    // 轻量合成测试图快速验证 lean / fast / balanced 与 smooth / carve + --cpu-only + --tone-stack / --solid-only
    let cli = zx_cli_bin();
    for (preset, mode, cpu_only) in [
        ("lean", "smooth", false),
        ("fast", "carve", false),
        ("balanced", "smooth", false),
        ("lean", "smooth", true),
    ] {
        let tag = if cpu_only {
            format!("{preset}_{mode}_cpu")
        } else {
            format!("{preset}_{mode}")
        };
        let case_dir = tmp.join(&tag);
        let extra: &[&str] = if cpu_only { &["--cpu-only"] } else { &[] };
        run_preset_mode_case_with_flags(
            &cli,
            &input_png,
            &case_dir,
            preset,
            mode,
            Some("24"),
            extra,
            true,
        );
    }

    // 验证 --tone-stack（balanced/artisan 下显式开启）与 --solid-only（master 下强制纯实色回退）
    run_preset_mode_case_with_flags(
        &cli,
        &input_png,
        &tmp.join("balanced_tone_stack"),
        "balanced",
        "smooth",
        Some("24"),
        &["--tone-stack", "--cpu-only"],
        false,
    );
    run_preset_mode_case_with_flags(
        &cli,
        &input_png,
        &tmp.join("master_solid_only_smoke"),
        "master",
        "smooth",
        Some("24"),
        &["--solid-only", "--cpu-only"],
        true,
    );

    // 若存在 release 二进制，同时端到端验证 artisan / balanced / standard / master / ultra 与 --solid-only / --tone-stack
    let release_cli = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("release")
        .join("zx-cli.exe");
    if release_cli.is_file() {
        for (preset, mode) in [
            ("artisan", "smooth"),
            ("balanced", "smooth"),
            ("standard", "carve"),
            ("master", "smooth"),
            ("ultra", "carve"),
        ] {
            let case_dir = tmp.join(format!("rel_{preset}_{mode}"));
            run_preset_mode_case(&release_cli, &input_png, &case_dir, preset, mode, Some("24"));
        }
        run_preset_mode_case_with_flags(
            &release_cli,
            &input_png,
            &tmp.join("rel_master_solid_only"),
            "master",
            "smooth",
            Some("24"),
            &["--solid-only"],
            true,
        );
        run_preset_mode_case_with_flags(
            &release_cli,
            &input_png,
            &tmp.join("rel_balanced_tone_stack"),
            "balanced",
            "smooth",
            Some("24"),
            &["--tone-stack"],
            false,
        );
    }

    // 校验指标计算函数可正常作用于实际输出目录产物（含 L1 MAE）
    let smoke_dir = tmp.join("lean_smooth");
    let orig = image::open(smoke_dir.join("target_orig.png"))
        .expect("open target_orig.png")
        .to_rgb8();
    let pred = image::open(smoke_dir.join("preview_white.png"))
        .expect("open preview_white.png")
        .to_rgb8();
    let orig_rgba = image::DynamicImage::ImageRgb8(orig.clone()).to_rgba8();
    let pred_rgba = image::DynamicImage::ImageRgb8(pred.clone()).to_rgba8();
    let (rmse, psnr) = compute_rmse_psnr(&orig, &pred);
    let l1_mae = compute_l1_mae(&orig_rgba, &pred_rgba);
    let ssim = compute_ssim(&orig, &pred, None);
    let edge_f1 = compute_edge_f1(&orig, &pred, 2, None);
    let de2000 = compute_mean_delta_e2000(&orig, &pred, None);
    assert!(rmse.is_finite() && psnr.is_finite());
    assert!(l1_mae.is_finite() && (0.0..=255.0).contains(&l1_mae));
    assert!((0.0..=1.0).contains(&ssim));
    assert!((0.0..=1.0).contains(&edge_f1));
    assert!(de2000.is_finite() && de2000 >= 0.0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
#[ignore]
fn test_all_presets_with_current_bin() {
    let tmp = std::env::temp_dir().join(format!(
        "zx_cli_all_presets_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");
    let input_png = tmp.join("synthetic.png");
    build_synthetic_portrait(&input_png);

    let cli = zx_cli_bin();
    for (preset, mode) in [
        ("lean", "smooth"),
        ("fast", "carve"),
        ("artisan", "smooth"),
        ("standard", "carve"),
        ("master", "smooth"),
        ("ultra", "carve"),
    ] {
        let case_dir = tmp.join(format!("{preset}_{mode}"));
        run_preset_mode_case(&cli, &input_png, &case_dir, preset, mode, Some("24"));
    }
    let _ = fs::remove_dir_all(&tmp);
}

fn shape_name(id: i32) -> &'static str {
    match id {
        SHAPE_RECT => "rect",
        SHAPE_TRIANGLE => "triangle",
        SHAPE_ELLIPSE => "ellipse",
        SHAPE_HEXAGON => "hexagon",
        SHAPE_TRAPEZOID => "trapezoid",
        SHAPE_PARALLELOGRAM => "parallelogram",
        SHAPE_HEART => "heart",
        SHAPE_STAR => "star",
        _ => "unknown",
    }
}

fn compute_fg_mask_and_roi(
    draft_cel: &RgbaImage,
    preview_rgba: &RgbaImage,
    project: Option<&BlueprintProject>,
) -> (Vec<u8>, [u32; 4]) {
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let total = w * h;
    let transparent_cnt = draft_cel.pixels().filter(|p| p.0[3] < 128).count();

    let mut mask = vec![0u8; total];
    if transparent_cnt > total / 100 {
        for y in 0..h {
            for x in 0..w {
                let da = draft_cel.get_pixel(x as u32, y as u32).0[3];
                let pa = preview_rgba.get_pixel(x as u32, y as u32).0[3];
                if da > 0 || pa > 0 {
                    mask[y * w + x] = 255;
                }
            }
        }
    } else if let Some(proj) = project {
        let fg_stickers: Vec<Sticker> = proj
            .stickers
            .iter()
            .enumerate()
            .filter(|(idx, _)| {
                proj.layer_meta
                    .get(*idx)
                    .map(|m| {
                        m.group != SemanticGroup::Background
                            && m.color_slot != ColorSlot::Background
                    })
                    .unwrap_or(true)
            })
            .map(|(_, s)| s.clone())
            .collect();
        let rendered_fg = if fg_stickers.is_empty() {
            preview_rgba.clone()
        } else {
            render_rgba(&fg_stickers, None, 1)
        };
        for y in 0..h {
            for x in 0..w {
                if rendered_fg.get_pixel(x as u32, y as u32).0[3] > 0 {
                    mask[y * w + x] = 255;
                }
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                if preview_rgba.get_pixel(x as u32, y as u32).0[3] > 0 {
                    mask[y * w + x] = 255;
                }
            }
        }
    }

    let (mut x0, mut y0, mut x1, mut y1) = (CANVAS_W, CANVAS_H, 0u32, 0u32);
    for y in 0..CANVAS_H {
        for x in 0..CANVAS_W {
            if mask[(y as usize) * w + (x as usize)] > 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        (vec![255u8; total], [0, 0, CANVAS_W, CANVAS_H])
    } else {
        (mask, [x0, y0, x1, y1])
    }
}

fn masked_rmse_psnr(a: &image::RgbImage, b: &image::RgbImage, mask: &[u8]) -> (f64, f64) {
    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for (&m, (pa, pb)) in mask.iter().zip(a.pixels().zip(b.pixels())) {
        if m == 0 {
            continue;
        }
        for ch in 0..3 {
            let d = pa.0[ch] as f64 - pb.0[ch] as f64;
            sse += d * d;
            cnt += 1;
        }
    }
    let rmse = (sse / (cnt.max(1) as f64)).sqrt();
    let psnr = 20.0 * (255.0 / rmse.max(1e-6)).log10();
    (rmse, psnr)
}

fn find_info_file(case_dir: &Path) -> Option<PathBuf> {
    if let Ok(rd) = fs::read_dir(case_dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension()
                .map(|e| e.eq_ignore_ascii_case("info"))
                .unwrap_or(false)
                && p.file_name()
                    .map(|n| !n.eq_ignore_ascii_case("ref_verify.info"))
                    .unwrap_or(true)
            {
                return Some(p);
            }
        }
    }
    let sibling = case_dir.with_extension("info");
    if sibling.is_file() {
        return Some(sibling);
    }
    None
}

#[derive(serde::Serialize)]
struct MetricBundle {
    rmse: f64,
    psnr: f64,
    l1_mae: f64,
    ssim: f64,
    edge_f1_2px: f64,
    mean_delta_e2000: f64,
}

#[derive(serde::Serialize)]
struct CaseEvalReport {
    case_name: String,
    layers: usize,
    opaque_100_count: usize,
    opaque_100_pct: f64,
    outside_count: usize,
    star_count: usize,
    heart_count: usize,
    audit_ready_to_export: bool,
    aesthetic_purity_pass: bool,
    unique_colors: usize,
    shapes: BTreeMap<String, usize>,
    ellipse_pct: f64,
    triangle_pct: f64,
    rect_pct: f64,
    info_sha256: Option<String>,
    verify_codec_sha256: Option<String>,
    sha256_match: Option<bool>,
    elapsed_secs: Option<f64>,
    accel_backend: Option<String>,
    fg_roi: [u32; 4],
    fg_coverage_pct: f64,
    full_vs_orig: MetricBundle,
    fg_vs_orig: MetricBundle,
    fg_roi_psnr_orig: f64,
    full_vs_draft: MetricBundle,
    fg_vs_draft: MetricBundle,
    fg_roi_psnr_draft: f64,
    ms_ssim: f64,
    macro_block_completeness: f64,
    contour_smoothness: f64,
    speckle_fragmentation_ratio: f64,
    human_craft_score: f64,
}

#[allow(dead_code)]
fn compute_human_crafted_metrics(
    draft_rgba: &RgbaImage,
    draft_white: &image::RgbImage,
    pred: &image::RgbImage,
    stickers: &[Sticker],
    project: Option<&BlueprintProject>,
    fg_ssim: f64,
    fg_edge_f1: f64,
) -> (f64, f64, f64, f64) {
    use std::collections::VecDeque;
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let n = w * h;
    let raw_d = draft_rgba.as_raw();
    let raw_dw = draft_white.as_raw();
    let raw_p = pred.as_raw();

    // 1. macro_block_completeness_pct: 检测 draft_cel.png 中 area >= 600 px 语义大区覆盖完整度
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    let mut macro_total = 0usize;
    let mut macro_matched = 0usize;
    for i in 0..n {
        if vis[i] {
            continue;
        }
        let o0 = i * 4;
        if raw_d[o0 + 3] < 128 {
            vis[i] = true;
            continue;
        }
        let r0 = raw_d[o0] as i32;
        let g0 = raw_d[o0 + 1] as i32;
        let b0 = raw_d[o0 + 2] as i32;
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            for nb in [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < w { Some(c + 1) } else { None },
                if y > 0 { Some(c - w) } else { None },
                if y + 1 < h { Some(c + w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if vis[nb] {
                    continue;
                }
                let on = nb * 4;
                if raw_d[on + 3] < 128 {
                    continue;
                }
                let dr = (raw_d[on] as i32 - r0).abs();
                let dg = (raw_d[on + 1] as i32 - g0).abs();
                let db = (raw_d[on + 2] as i32 - b0).abs();
                if dr <= 3 && dg <= 3 && db <= 3 {
                    vis[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        if comp.len() >= 600 {
            macro_total += comp.len();
            for &pi in &comp {
                let po = pi * 3;
                let dr = raw_dw[po] as i32 - raw_p[po] as i32;
                let dg = raw_dw[po + 1] as i32 - raw_p[po + 1] as i32;
                let db = raw_dw[po + 2] as i32 - raw_p[po + 2] as i32;
                if dr * dr + dg * dg + db * db <= 1444 {
                    macro_matched += 1;
                }
            }
        }
    }
    let macro_block_completeness_pct = if macro_total > 0 {
        (macro_matched as f64 * 100.0 / macro_total as f64).clamp(0.0, 100.0)
    } else {
        100.0
    };

    // 2. contour_smoothness_score (0..1): 渲染边切线方向连续性 + 平滑贴纸占比
    let lum_at = |x: usize, y: usize| -> f64 {
        let o = (y * w + x) * 3;
        0.299 * raw_p[o] as f64 + 0.587 * raw_p[o + 1] as f64 + 0.114 * raw_p[o + 2] as f64
    };
    let mut gx_arr = vec![0.0f32; n];
    let mut gy_arr = vec![0.0f32; n];
    let mut is_edge = vec![false; n];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let gx = -lum_at(x - 1, y - 1) + lum_at(x + 1, y - 1)
                - 2.0 * lum_at(x - 1, y)
                + 2.0 * lum_at(x + 1, y)
                - lum_at(x - 1, y + 1)
                + lum_at(x + 1, y + 1);
            let gy = -lum_at(x - 1, y - 1)
                - 2.0 * lum_at(x, y - 1)
                - lum_at(x + 1, y - 1)
                + lum_at(x - 1, y + 1)
                + 2.0 * lum_at(x, y + 1)
                + lum_at(x + 1, y + 1);
            let mag = gx.hypot(gy);
            let idx = y * w + x;
            if mag >= 45.0 {
                gx_arr[idx] = (gx / mag) as f32;
                gy_arr[idx] = (gy / mag) as f32;
                is_edge[idx] = true;
            }
        }
    }
    let mut cont_sum = 0.0f64;
    let mut cont_cnt = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if !is_edge[idx] {
                continue;
            }
            for nb in [idx + 1, idx + w] {
                if is_edge[nb] {
                    let dot = (gx_arr[idx] * gx_arr[nb] + gy_arr[idx] * gy_arr[nb]).clamp(-1.0, 1.0);
                    cont_sum += 0.5 * (1.0 + dot as f64);
                    cont_cnt += 1;
                }
            }
        }
    }
    let dir_cont = if cont_cnt > 0 {
        (cont_sum / cont_cnt as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let smooth_prim_avg = if stickers.is_empty() {
        1.0
    } else {
        stickers
            .iter()
            .map(|s| {
                if matches!(s.shape_id, SHAPE_ELLIPSE | SHAPE_HEART | SHAPE_STAR) {
                    1.0
                } else {
                    0.70
                }
            })
            .sum::<f64>()
            / stickers.len() as f64
    };
    let contour_smoothness_score = (0.65 * dir_cont + 0.35 * smooth_prim_avg).clamp(0.0, 1.0);

    // 3. tiny_mosaic_waste_pct: 非五官 ROI 区面积 < 400 px^2 碎渣层占比
    let total = stickers.len();
    let tiny_mosaic_cnt = if total == 0 {
        0usize
    } else {
        stickers
            .iter()
            .enumerate()
            .filter(|&(i, s)| {
                let is_protected = project
                    .and_then(|p| p.layer_meta.get(i))
                    .map(|m| {
                        m.role.starts_with("roi_")
                            || m.role.contains("carve")
                            || m.role == "roi_highlight"
                            || matches!(
                                m.group,
                                SemanticGroup::Eyes | SemanticGroup::FaceLineart | SemanticGroup::Frame
                            )
                    })
                    .unwrap_or(false);
                !is_protected && s.area() < 400.0
            })
            .count()
    };
    let tiny_mosaic_waste_pct = if total > 0 {
        tiny_mosaic_cnt as f64 * 100.0 / total as f64
    } else {
        0.0
    };

    // 4. human_crafted_score (0..100)
    let human_crafted_score = (0.35 * macro_block_completeness_pct
        + 0.25 * (contour_smoothness_score * 100.0)
        + 0.20 * (fg_ssim.clamp(0.0, 1.0) * 100.0)
        + 0.12 * (fg_edge_f1.clamp(0.0, 1.0) * 100.0)
        + 0.08 * (100.0 - tiny_mosaic_waste_pct).max(0.0))
    .clamp(0.0, 100.0);

    (
        macro_block_completeness_pct,
        contour_smoothness_score,
        tiny_mosaic_waste_pct,
        human_crafted_score,
    )
}

fn evaluate_case_dir(case_dir: &Path) -> CaseEvalReport {
    let case_name = case_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "case".into());

    let layers_path = case_dir.join("layers.json");
    let layers_txt = fs::read_to_string(&layers_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", layers_path.display()));
    let stickers: Vec<Sticker> =
        serde_json::from_str(&layers_txt).expect("parse layers.json");

    let project_path = case_dir.join("project.json");
    let project: Option<BlueprintProject> = fs::read_to_string(&project_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());

    let total = stickers.len();
    let opaque_100_count = stickers.iter().filter(|s| s.transparency == 100).count();
    let opaque_100_pct = if total > 0 {
        opaque_100_count as f64 * 100.0 / total as f64
    } else {
        0.0
    };
    let audit = audit_blueprint(&stickers, None);
    let heart_count = stickers.iter().filter(|s| s.shape_id == SHAPE_HEART).count();
    let aesthetic_purity_pass = audit
        .items
        .iter()
        .find(|i| i.key == "aesthetic_purity")
        .map(|i| i.status == AuditStatus::Pass)
        .unwrap_or(false);

    let mut shapes: BTreeMap<String, usize> = BTreeMap::new();
    let mut colors: HashSet<i32> = HashSet::new();
    for s in &stickers {
        *shapes.entry(shape_name(s.shape_id).to_string()).or_insert(0) += 1;
        colors.insert(s.paster_id);
    }
    let pct_of = |name: &str| -> f64 {
        if total == 0 {
            0.0
        } else {
            *shapes.get(name).unwrap_or(&0) as f64 * 100.0 / total as f64
        }
    };

    let info_path = find_info_file(case_dir);
    let info_sha256 = info_path
        .as_ref()
        .and_then(|p| fs::read(p).ok())
        .map(|b| sha256_hex(&b));
    let ref_verify_path = case_dir.join("ref_verify.info");
    let verify_codec_sha256 =
        run_official_verify_codec(&layers_path, &ref_verify_path).map(|(sha, _)| sha);
    let sha256_match = match (&info_sha256, &verify_codec_sha256) {
        (Some(a), Some(b)) => Some(a == b),
        _ => None,
    };

    let orig_rgba = image::open(case_dir.join("target_orig.png"))
        .expect("open target_orig.png")
        .to_rgba8();
    let orig = image::DynamicImage::ImageRgba8(orig_rgba.clone()).to_rgb8();
    let pred = image::open(case_dir.join("preview_white.png"))
        .expect("open preview_white.png")
        .to_rgb8();
    let pred_rgba = image::open(case_dir.join("preview_rgba.png"))
        .expect("open preview_rgba.png")
        .to_rgba8();
    let draft_rgba = image::open(case_dir.join("draft_cel.png"))
        .expect("open draft_cel.png")
        .to_rgba8();
    let draft_white = composite_on_color(&draft_rgba, [255, 255, 255]);

    let (fg_mask, fg_roi) = compute_fg_mask_and_roi(&draft_rgba, &pred_rgba, project.as_ref());
    let fg_pixels = fg_mask.iter().filter(|&&m| m > 0).count();
    let fg_coverage_pct = fg_pixels as f64 * 100.0 / ((CANVAS_W * CANVAS_H) as f64);

    let (full_rmse_o, full_psnr_o) = compute_rmse_psnr(&orig, &pred);
    let (fg_rmse_o, fg_psnr_o) = masked_rmse_psnr(&orig, &pred, &fg_mask);
    let (_, fg_roi_psnr_orig) = compute_roi_rmse_psnr(&orig, &pred, fg_roi);

    let (full_rmse_d, full_psnr_d) = compute_rmse_psnr(&draft_white, &pred);
    let (fg_rmse_d, fg_psnr_d) = masked_rmse_psnr(&draft_white, &pred, &fg_mask);
    let (_, fg_roi_psnr_draft) = compute_roi_rmse_psnr(&draft_white, &pred, fg_roi);

    let case_meta: Option<serde_json::Value> = fs::read_to_string(case_dir.join("case_meta.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let elapsed_secs = case_meta
        .as_ref()
        .and_then(|v| v.get("elapsed_secs").and_then(|x| x.as_f64()));
    let accel_backend = case_meta
        .as_ref()
        .and_then(|v| v.get("accel_backend").and_then(|x| x.as_str()).map(|s| s.to_string()));

    let orig_white_rgba = image::DynamicImage::ImageRgb8(orig.clone()).to_rgba8();
    let pred_white_rgba = image::DynamicImage::ImageRgb8(pred.clone()).to_rgba8();
    let draft_white_rgba = image::DynamicImage::ImageRgb8(draft_white.clone()).to_rgba8();
    let fg_mask_u8: Vec<u8> = fg_mask.iter().map(|&m| if m > 0 { 255 } else { 0 }).collect();

    let full_vs_draft = MetricBundle {
        rmse: full_rmse_d,
        psnr: full_psnr_d,
        l1_mae: compute_l1_mae(&draft_white_rgba, &pred_white_rgba),
        ssim: compute_ssim(&draft_white, &pred, None),
        edge_f1_2px: compute_edge_f1(&draft_white, &pred, 2, None),
        mean_delta_e2000: compute_mean_delta_e2000(&draft_white, &pred, None),
    };
    let fg_vs_draft = MetricBundle {
        rmse: fg_rmse_d,
        psnr: fg_psnr_d,
        l1_mae: compute_l1_mae_masked(&draft_white_rgba, &pred_white_rgba, &fg_mask_u8),
        ssim: compute_ssim(&draft_white, &pred, Some(fg_roi)),
        edge_f1_2px: compute_edge_f1(&draft_white, &pred, 2, Some(fg_roi)),
        mean_delta_e2000: compute_mean_delta_e2000(&draft_white, &pred, Some(&fg_mask)),
    };
    let roi_mask_vec: Option<Vec<u8>> = project.as_ref().map(|proj| {
        let mut rm = vec![0u8; (CANVAS_W * CANVAS_H) as usize];
        for (idx, s) in stickers.iter().enumerate() {
            let is_roi = proj
                .layer_meta
                .get(idx)
                .map(|m| {
                    m.role.starts_with("roi_")
                        || matches!(
                            m.group,
                            SemanticGroup::Eyes | SemanticGroup::FaceLineart
                        )
                })
                .unwrap_or(false);
            if is_roi {
                let (cx, cy) = s.center();
                let rx = (s.size_x * 0.5).max(8.0);
                let ry = (s.size_y * 0.5).max(8.0);
                let x0 = (cx - rx).floor().max(0.0) as u32;
                let x1 = (cx + rx).ceil().min(CANVAS_W as f64) as u32;
                let y0 = (cy - ry).floor().max(0.0) as u32;
                let y1 = (cy + ry).ceil().min(CANVAS_H as f64) as u32;
                for y in y0..y1 {
                    let row = (y * CANVAS_W) as usize;
                    for x in x0..x1 {
                        rm[row + x as usize] = 255;
                    }
                }
            }
        }
        rm
    });
    let human_metrics = zx_core::evaluate_human_craft_metrics(
        &orig_rgba,
        &pred_rgba,
        &fg_mask_u8,
        &stickers,
        roi_mask_vec.as_deref(),
    );

    CaseEvalReport {
        case_name,
        layers: total,
        opaque_100_count,
        opaque_100_pct,
        outside_count: audit.outside_count,
        star_count: audit.star_count,
        heart_count,
        audit_ready_to_export: audit.ready_to_export,
        aesthetic_purity_pass,
        unique_colors: colors.len(),
        ellipse_pct: pct_of("ellipse"),
        triangle_pct: pct_of("triangle"),
        rect_pct: pct_of("rect"),
        shapes,
        info_sha256,
        verify_codec_sha256,
        sha256_match,
        elapsed_secs,
        accel_backend,
        fg_roi,
        fg_coverage_pct,
        full_vs_orig: MetricBundle {
            rmse: full_rmse_o,
            psnr: full_psnr_o,
            l1_mae: compute_l1_mae(&orig_white_rgba, &pred_white_rgba),
            ssim: compute_ssim(&orig, &pred, None),
            edge_f1_2px: compute_edge_f1(&orig, &pred, 2, None),
            mean_delta_e2000: compute_mean_delta_e2000(&orig, &pred, None),
        },
        fg_vs_orig: MetricBundle {
            rmse: fg_rmse_o,
            psnr: fg_psnr_o,
            l1_mae: compute_l1_mae_masked(&orig_white_rgba, &pred_white_rgba, &fg_mask_u8),
            ssim: compute_ssim(&orig, &pred, Some(fg_roi)),
            edge_f1_2px: compute_edge_f1(&orig, &pred, 2, Some(fg_roi)),
            mean_delta_e2000: compute_mean_delta_e2000(&orig, &pred, Some(&fg_mask)),
        },
        fg_roi_psnr_orig,
        full_vs_draft,
        fg_vs_draft,
        fg_roi_psnr_draft,
        ms_ssim: human_metrics.ms_ssim,
        macro_block_completeness: human_metrics.macro_block_completeness,
        contour_smoothness: human_metrics.contour_smoothness,
        speckle_fragmentation_ratio: human_metrics.speckle_fragmentation_ratio,
        human_craft_score: human_metrics.human_craft_score,
    }
}

#[test]
#[ignore]
fn eval_out_dir_quantitative_metrics() {
    let target = std::env::var("ZX_EVAL_DIR").unwrap_or_else(|_| {
        r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\eval_round1"
            .to_string()
    });
    let root = PathBuf::from(&target);
    assert!(root.exists(), "ZX_EVAL_DIR does not exist: {}", root.display());

    let mut dirs = Vec::new();
    if root.join("layers.json").is_file() {
        dirs.push(root.clone());
    } else {
        for ent in fs::read_dir(&root).expect("read ZX_EVAL_DIR").flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("layers.json").is_file() {
                dirs.push(p);
            }
        }
        dirs.sort();
    }
    assert!(
        !dirs.is_empty(),
        "no out_dir containing layers.json found under {}",
        root.display()
    );

    let mut reports = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let rep = evaluate_case_dir(&dir);
        println!(
            "[EVAL] {} | L={} | T100={:.1}% | Out={} | ShaMatch={:?} | Colors={} | Ell={:.1}% Tri={:.1}% Rect={:.1}%",
            rep.case_name,
            rep.layers,
            rep.opaque_100_pct,
            rep.outside_count,
            rep.sha256_match,
            rep.unique_colors,
            rep.ellipse_pct,
            rep.triangle_pct,
            rep.rect_pct,
        );
        println!(
            "  Full->Orig:  PSNR={:.2} SSIM={:.4} EdgeF1={:.4} dE2000={:.2} | FG->Orig:  PSNR={:.2} (ROI={:.2}) SSIM={:.4} EdgeF1={:.4} dE2000={:.2}",
            rep.full_vs_orig.psnr,
            rep.full_vs_orig.ssim,
            rep.full_vs_orig.edge_f1_2px,
            rep.full_vs_orig.mean_delta_e2000,
            rep.fg_vs_orig.psnr,
            rep.fg_roi_psnr_orig,
            rep.fg_vs_orig.ssim,
            rep.fg_vs_orig.edge_f1_2px,
            rep.fg_vs_orig.mean_delta_e2000,
        );
        println!(
            "  Full->Draft: PSNR={:.2} SSIM={:.4} EdgeF1={:.4} dE2000={:.2} | FG->Draft: PSNR={:.2} (ROI={:.2}) SSIM={:.4} EdgeF1={:.4} dE2000={:.2}",
            rep.full_vs_draft.psnr,
            rep.full_vs_draft.ssim,
            rep.full_vs_draft.edge_f1_2px,
            rep.full_vs_draft.mean_delta_e2000,
            rep.fg_vs_draft.psnr,
            rep.fg_roi_psnr_draft,
            rep.fg_vs_draft.ssim,
            rep.fg_vs_draft.edge_f1_2px,
            rep.fg_vs_draft.mean_delta_e2000,
        );
        println!(
            "  HumanCraft:  MS-SSIM={:.4} | MacroComplete={:.1}% | Smoothness={:.4} | Speckle={:.1}% | HumanScore={:.1}",
            rep.ms_ssim,
            rep.macro_block_completeness * 100.0,
            rep.contour_smoothness,
            rep.speckle_fragmentation_ratio * 100.0,
            rep.human_craft_score,
        );
        reports.push(rep);
    }

    let summary_path = root.join("metrics_summary.json");
    fs::write(
        &summary_path,
        serde_json::to_string_pretty(&reports).expect("serialize metrics_summary.json"),
    )
    .expect("write metrics_summary.json");
    println!("METRICS_SUMMARY_WRITTEN {}", summary_path.display());
}

/// 一键全量 11 组验收目标 + R4 全对照案例评测入口（RTX 4090 GPU 主路径，可通过 `ZX_EVAL_DIR` 指定输出目录）。
#[test]
#[ignore]
fn eval_11_targets_full_suite() {
    use std::time::Instant;

    let out_root = PathBuf::from(std::env::var("ZX_EVAL_DIR").unwrap_or_else(|_| {
        r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\eval_m4_full"
            .to_string()
    }));
    fs::create_dir_all(&out_root).expect("create ZX_EVAL_DIR");

    let cli = zx_cli_bin();
    let dev_out = Command::new(&cli)
        .arg("devices")
        .output()
        .expect("probe zx-cli devices");
    let dev_txt = String::from_utf8_lossy(&dev_out.stdout).into_owned();
    let dev_json: serde_json::Value = serde_json::from_str(&dev_txt).unwrap_or_default();
    let gpu_label = dev_json
        .get("wgpu_adapters")
        .and_then(|a| a.as_array())
        .and_then(|arr| arr.first())
        .map(|g| {
            format!(
                "{} ({})",
                g.get("backend").and_then(|v| v.as_str()).unwrap_or("Unknown"),
                g.get("name").and_then(|v| v.as_str()).unwrap_or("Unknown")
            )
        })
        .unwrap_or_else(|| "Unknown".to_string());
    let cpu_threads = dev_json
        .get("cpu_threads")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    println!("=== eval_11_targets_full_suite | CLI={} | GPU={} | CPU_threads={} ===", cli.display(), gpu_label, cpu_threads);

    let targets_dir = Path::new(r"C:\Users\34535\.gemini\antigravity\scratch\teamwork_tmp\66f36957-0564-44cc-91d2-111790722ddc\ref_frames\targets");
    let upload_dir = Path::new(r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded");
    let new_shot_path = Path::new(r"D:\Allcodes\诛仙世界蓝图生成器\素材\截图 2026-12-31 15-28-11.png");

    struct EvalCase<'a> {
        name: &'a str,
        input: PathBuf,
        preset: &'a str,
        mode: &'a str,
        bg: &'a str,
        layout: &'a str,
        right_margin: &'a str,
    }

    let cases: Vec<EvalCase> = vec![
        // 1. bv1_gojo (ref_4x3)
        EvalCase { name: "gojo_keep_smooth_artisan", input: targets_dir.join("gojo_ref_4x3.jpg"), preset: "artisan", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "gojo_keep_smooth_master", input: targets_dir.join("gojo_ref_4x3.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        // 2. bv2_whale (ref_4x3)
        EvalCase { name: "whale_keep_smooth_artisan", input: targets_dir.join("whale_ref_4x3.jpg"), preset: "artisan", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "whale_keep_smooth_master", input: targets_dir.join("whale_ref_4x3.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        // 3. 0ebf15fc
        EvalCase { name: "0ebf15fc_keep_smooth_artisan", input: upload_dir.join("media_1798621316483_0ebf15fc.jpg"), preset: "artisan", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "0ebf15fc_keep_smooth_master", input: upload_dir.join("media_1798621316483_0ebf15fc.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "0ebf15fc_trans_smooth_artisan", input: upload_dir.join("media_1798621316483_0ebf15fc.jpg"), preset: "artisan", mode: "smooth", bg: "transparent", layout: "center", right_margin: "0.0" },
        // 4. 21ad9f66
        EvalCase { name: "21ad9f66_keep_smooth_artisan", input: upload_dir.join("media_1798618601595_21ad9f66.jpg"), preset: "artisan", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "21ad9f66_keep_smooth_master", input: upload_dir.join("media_1798618601595_21ad9f66.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "21ad9f66_trans_smooth_artisan", input: upload_dir.join("media_1798618601595_21ad9f66.jpg"), preset: "artisan", mode: "smooth", bg: "transparent", layout: "center", right_margin: "0.0" },
        // 5. 4cb56b46
        EvalCase { name: "4cb56b46_trans_smooth_artisan", input: upload_dir.join("media_1798550418242_4cb56b46.jpg"), preset: "artisan", mode: "smooth", bg: "transparent", layout: "center", right_margin: "0.0" },
        EvalCase { name: "4cb56b46_trans_smooth_master", input: upload_dir.join("media_1798550418242_4cb56b46.jpg"), preset: "master", mode: "smooth", bg: "transparent", layout: "center", right_margin: "0.0" },
        // 6. d619d6e9
        EvalCase { name: "d619d6e9_trans_carve_artisan", input: upload_dir.join("media_1798552588723_d619d6e9.jpg"), preset: "artisan", mode: "carve", bg: "transparent", layout: "center", right_margin: "0.0" },
        EvalCase { name: "d619d6e9_trans_carve_master", input: upload_dir.join("media_1798552588723_d619d6e9.jpg"), preset: "master", mode: "carve", bg: "transparent", layout: "center", right_margin: "0.0" },
        // 7..10. 4 张真实客单图 (Master)
        EvalCase { name: "b8e9def6_keep_smooth_master", input: upload_dir.join("media_1798618021750_b8e9def6.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "232e0d14_keep_smooth_master", input: upload_dir.join("media_1798618026595_232e0d14.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "d5e20ee2_keep_smooth_master", input: upload_dir.join("media_1798618030796_d5e20ee2.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        EvalCase { name: "76f5d2fe_keep_smooth_master", input: upload_dir.join("media_1798618035368_76f5d2fe.jpg"), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
        // 11. 新增测试截图 (Master)
        EvalCase { name: "new_shot_keep_smooth_master", input: new_shot_path.to_path_buf(), preset: "master", mode: "smooth", bg: "keep", layout: "fit", right_margin: "0.0" },
    ];

    let only_master = std::env::var("ZX_EVAL_ONLY_MASTER").ok().as_deref() == Some("1");
    let eval_filter = std::env::var("ZX_EVAL_FILTER").ok();
    let mut reports = Vec::with_capacity(cases.len());

    for c in cases {
        if only_master && c.preset != "master" {
            continue;
        }
        if let Some(ref f_str) = eval_filter {
            let tokens: Vec<&str> = f_str.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if !tokens.is_empty() && !tokens.iter().any(|t| c.name.contains(t)) {
                continue;
            }
        }
        assert!(c.input.is_file(), "missing input image: {}", c.input.display());
        let case_dir = out_root.join(c.name);
        fs::create_dir_all(&case_dir).expect("create case_dir");
        let out_info = case_dir.join(format!("{}.info", c.name));

        let t0 = Instant::now();
        let res = Command::new(&cli)
            .arg("generate")
            .arg(&c.input)
            .arg("--preset")
            .arg(c.preset)
            .arg("--mode")
            .arg(c.mode)
            .arg("--bg")
            .arg(c.bg)
            .arg("--layout")
            .arg(c.layout)
            .arg("--right-margin")
            .arg(c.right_margin)
            .arg("--template")
            .arg("transparent")
            .arg("--out")
            .arg(&out_info)
            .arg("--out-dir")
            .arg(&case_dir)
            .output()
            .expect("execute zx-cli generate");
        let elapsed_secs = t0.elapsed().as_secs_f64();

        let stdout = String::from_utf8_lossy(&res.stdout);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            res.status.success(),
            "zx-cli generate failed for {}: stdout={stdout}\nstderr={stderr}",
            c.name
        );

        for req_file in [
            "layers.json",
            "draft_cel.png",
            "preview_white.png",
            "preview_dark.png",
            "compare_4x.png",
            "project.json",
            "audit.json",
            "target_orig.png",
        ] {
            assert!(
                case_dir.join(req_file).is_file(),
                "missing artifact {req_file} for {}",
                c.name
            );
        }

        fs::write(
            case_dir.join("case_meta.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "elapsed_secs": elapsed_secs,
                "accel_backend": gpu_label,
                "cpu_threads": cpu_threads,
                "preset": c.preset,
                "mode": c.mode,
                "bg": c.bg,
                "layout": c.layout,
                "right_margin": c.right_margin,
            }))
            .unwrap(),
        )
        .expect("write case_meta.json");

        let rep = evaluate_case_dir(&case_dir);
        assert!((1..=400).contains(&rep.layers), "invalid layer count {} for {}", rep.layers, c.name);
        assert_eq!(rep.outside_count, 0, "outside_count != 0 for {}", c.name);
        assert_eq!(rep.star_count, 0, "star_count != 0 for {}", c.name);
        assert_eq!(rep.heart_count, 0, "heart_count != 0 for {}", c.name);
        assert!(
            rep.audit_ready_to_export && rep.aesthetic_purity_pass,
            "audit or aesthetic_purity failed for {} (ready={}, purity_pass={})",
            c.name,
            rep.audit_ready_to_export,
            rep.aesthetic_purity_pass
        );
        if c.preset != "master" {
            assert_eq!(rep.opaque_100_count, rep.layers, "Transparency != 100 in {}", c.name);
        }
        if let Some(matched) = rep.sha256_match {
            assert!(matched, "SHA256 mismatch vs verify_codec.cjs for {}", c.name);
        }
        let model_line = stdout
            .lines()
            .find(|l| l.contains("模型目录:") || l.contains("Stage1 色稿完成:"))
            .unwrap_or("");

        println!(
            "[11-SUITE] {} | {:.2}s | L={} (T100={:.1}%) | Out={} | ShaMatch={:?} | FG->Orig PSNR={:.2} SSIM={:.4} L1={:.2} EdgeF1={:.4} dE2000={:.2} | Full->Orig PSNR={:.2} SSIM={:.4} L1={:.2} | {}",
            rep.case_name,
            elapsed_secs,
            rep.layers,
            rep.opaque_100_pct,
            rep.outside_count,
            rep.sha256_match,
            rep.fg_vs_orig.psnr,
            rep.fg_vs_orig.ssim,
            rep.fg_vs_orig.l1_mae,
            rep.fg_vs_orig.edge_f1_2px,
            rep.fg_vs_orig.mean_delta_e2000,
            rep.full_vs_orig.psnr,
            rep.full_vs_orig.ssim,
            rep.full_vs_orig.l1_mae,
            model_line,
        );
        reports.push(rep);
    }

    let summary_path = out_root.join("metrics_summary.json");
    fs::write(
        &summary_path,
        serde_json::to_string_pretty(&reports).expect("serialize metrics_summary.json"),
    )
    .expect("write metrics_summary.json");
    println!("FULL_11_SUITE_SUMMARY_WRITTEN {}", summary_path.display());
}

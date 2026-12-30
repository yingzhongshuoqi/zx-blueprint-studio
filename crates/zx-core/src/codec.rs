//! 与官方 `app/本地重绘/生成器.html` 100% 逐字节等价的《诛仙世界》V1 `.info` 编解码器。

use crate::palette::{
    sticker_outside, Sticker, CANVAS_HF, CANVAS_WF, MAX_LAYERS, MIN_SIZE, PALETTE_IDS,
};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

const MAX_INFO_CHARS: usize = 4 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("蓝图文件过大或格式不合法: {0}")]
    InvalidFormat(String),
    #[error("第 {layer} 层贴纸校验失败: {reason}")]
    InvalidLayer { layer: usize, reason: String },
    #[error("Base64 解码失败: {0}")]
    Base64(String),
    #[error("UTF-8 或 JSON 解析失败: {0}")]
    Json(String),
    #[error("导出回读一致性校验失败: {0}")]
    RoundTripMismatch(String),
    #[error("IO 错误: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ModuleEntry {
    pub module_content: String,
    pub module_type: String,
    pub position_x: f64,
    pub position_y: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct BlueprintDoc {
    pub module_data: Vec<ModuleEntry>,
    pub paster_data: Vec<Sticker>,
    pub version: i32,
}

impl BlueprintDoc {
    pub fn from_stickers(stickers: Vec<Sticker>) -> Self {
        Self {
            module_data: Vec::new(),
            paster_data: stickers,
            version: 1,
        }
    }
}

/// 精确复刻官方 JS `Codec.decimal(n)`：
/// - 有限整数输出 `<int>.0`；
/// - 非整数保留 17 位有效数字（IEEE-754 银行家舍入 ROUND_HALF_EVEN）；
/// - 指数 `k < -4 || k >= 17` 采用科学计数法 `d.dddde±kk`，否则定点小数（整值末尾带 `.0`）。
pub fn format_decimal_v1(n: f64) -> Result<String, CodecError> {
    if !n.is_finite() {
        return Err(CodecError::InvalidFormat(format!("非有限浮点数: {n}")));
    }
    if n == 0.0 {
        return Ok("0.0".to_string());
    }
    let abs = n.abs();
    if abs.fract() == 0.0 && abs <= 9_007_199_254_740_991.0 {
        return Ok(format!("{:.0}.0", n));
    }

    let sign = if n < 0.0 { "-" } else { "" };
    // Rust 的 `{:.16e}` 对 f64 按精确 IEEE-754 十进制转换并执行 round-half-even（17 位有效数字）
    let sci = format!("{abs:.16e}");
    let (mantissa, exp_str) = sci
        .split_once('e')
        .ok_or_else(|| CodecError::InvalidFormat(format!("浮点格式化异常: {sci}")))?;
    let k: i32 = exp_str
        .parse()
        .map_err(|_| CodecError::InvalidFormat(format!("指数解析失败: {exp_str}")))?;
    let mut digits = mantissa.replace('.', "");
    while digits.ends_with('0') && digits.len() > 1 {
        digits.pop();
    }
    if digits == "0" {
        return Ok("0.0".to_string());
    }

    if !(-4..17).contains(&k) {
        let head = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        let esign = if k < 0 { '-' } else { '+' };
        return Ok(format!("{sign}{head}e{esign}{:02}", k.abs()));
    }
    if k < 0 {
        let zeros = "0".repeat((-1 - k) as usize);
        return Ok(format!("{sign}0.{zeros}{digits}"));
    }
    let int_len = (k + 1) as usize;
    if int_len >= digits.len() {
        let zeros = "0".repeat(int_len - digits.len());
        return Ok(format!("{sign}{digits}{zeros}.0"));
    }
    Ok(format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..]))
}

/// 基础结构检查（允许读取含模块或非标准范围的外部原始样本）。
pub fn check_doc(doc: &BlueprintDoc) -> Result<(), CodecError> {
    if doc.version != 1 {
        return Err(CodecError::InvalidFormat(format!(
            "仅支持 Version 1 个人主页蓝图，当前 Version={}",
            doc.version
        )));
    }
    if doc.paster_data.len() > 4096 || doc.module_data.len() > 4096 {
        return Err(CodecError::InvalidFormat(
            "蓝图中的贴纸或模块过多（>4096）".to_string(),
        ));
    }
    for m in &doc.module_data {
        if !m.position_x.is_finite() || !m.position_y.is_finite() {
            return Err(CodecError::InvalidFormat("模块坐标为非有限数值".to_string()));
        }
    }
    for (i, p) in doc.paster_data.iter().enumerate() {
        if !p.position_x.is_finite()
            || !p.position_y.is_finite()
            || !p.size_x.is_finite()
            || !p.size_y.is_finite()
        {
            return Err(CodecError::InvalidLayer {
                layer: i + 1,
                reason: "浮点坐标或尺寸无效".to_string(),
            });
        }
    }
    Ok(())
}

/// 严格 V1 导出校验（与官方 `Codec.verify` 完全一致）。
pub fn verify_v1(doc: &BlueprintDoc, strict_palette: bool) -> Result<(), CodecError> {
    check_doc(doc)?;
    if !doc.module_data.is_empty() {
        return Err(CodecError::InvalidFormat(
            "图片蓝图不能含有主页模块".to_string(),
        ));
    }
    if doc.paster_data.is_empty() || doc.paster_data.len() > MAX_LAYERS {
        return Err(CodecError::InvalidFormat(format!(
            "导出需要 1 至 {MAX_LAYERS} 层贴纸，当前为 {} 层",
            doc.paster_data.len()
        )));
    }
    for (i, p) in doc.paster_data.iter().enumerate() {
        let layer = i + 1;
        if p.flip_type != 0 || p.group_id != -1 {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!("FlipType={} 或 GroupId={} 非法", p.flip_type, p.group_id),
            });
        }
        if p.paster_id < 1 || p.shape_id < 361360 || p.shape_id > 361367 {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!("PasterId={} 或 ShapeId={} 无效", p.paster_id, p.shape_id),
            });
        }
        if strict_palette && !PALETTE_IDS.contains(&p.paster_id) {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!("PasterId={} 不在官方 V1 20 色表内", p.paster_id),
            });
        }
        if !(0..=359).contains(&p.rotation) || !(1..=100).contains(&p.transparency) {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!("Rotation={} 或 Transparency={} 越界", p.rotation, p.transparency),
            });
        }
        if p.size_x < MIN_SIZE || p.size_y < MIN_SIZE {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!("宽高必须至少为 10，当前 ({}, {})", p.size_x, p.size_y),
            });
        }
        if p.position_x < 0.0
            || p.position_y < 0.0
            || p.position_x + p.size_x > CANVAS_WF
            || p.position_y + p.size_y > CANVAS_HF
        {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!(
                    "未旋转框超出 1280×960 画布：({}, {}, {}, {})",
                    p.position_x, p.position_y, p.size_x, p.size_y
                ),
            });
        }
        if sticker_outside(p) {
            return Err(CodecError::InvalidLayer {
                layer,
                reason: format!(
                    "旋转后四角超出 1280×960 画布：({}, {}, {}, {}, rot={})",
                    p.position_x, p.position_y, p.size_x, p.size_y, p.rotation
                ),
            });
        }
    }
    Ok(())
}

fn format_doc_json(doc: &BlueprintDoc) -> Result<String, CodecError> {
    let mut out = String::with_capacity(doc.paster_data.len() * 260 + 128);
    out.push_str("{\n\t\"ModuleData\" : ");
    if doc.module_data.is_empty() {
        out.push_str("[]");
    } else {
        out.push_str("\n\t[\n");
        for (i, m) in doc.module_data.iter().enumerate() {
            let content = serde_json::to_string(&m.module_content)
                .map_err(|e| CodecError::Json(e.to_string()))?;
            let mtype = serde_json::to_string(&m.module_type)
                .map_err(|e| CodecError::Json(e.to_string()))?;
            let px = serde_json::to_string(&m.position_x)
                .map_err(|e| CodecError::Json(e.to_string()))?;
            let py = serde_json::to_string(&m.position_y)
                .map_err(|e| CodecError::Json(e.to_string()))?;
            out.push_str(&format!(
                "\t\t{{\n\t\t\t\"ModuleContent\" : {content},\n\t\t\t\"ModuleType\" : {mtype},\n\t\t\t\"PositionX\" : {px},\n\t\t\t\"PositionY\" : {py}\n\t\t}}"
            ));
            if i + 1 < doc.module_data.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("\t]");
    }

    out.push_str(",\n\t\"PasterData\" : ");
    if doc.paster_data.is_empty() {
        out.push_str("[]");
    } else {
        out.push_str("\n\t[\n");
        for (i, p) in doc.paster_data.iter().enumerate() {
            let px = format_decimal_v1(p.position_x)?;
            let py = format_decimal_v1(p.position_y)?;
            let sx = format_decimal_v1(p.size_x)?;
            let sy = format_decimal_v1(p.size_y)?;
            out.push_str(&format!(
                "\t\t{{\n\t\t\t\"FlipType\" : {},\n\t\t\t\"GroupId\" : {},\n\t\t\t\"PasterId\" : {},\n\t\t\t\"PositionX\" : {px},\n\t\t\t\"PositionY\" : {py},\n\t\t\t\"Rotation\" : {},\n\t\t\t\"ShapeId\" : {},\n\t\t\t\"SizeX\" : {sx},\n\t\t\t\"SizeY\" : {sy},\n\t\t\t\"Transparency\" : {}\n\t\t}}",
                p.flip_type, p.group_id, p.paster_id, p.rotation, p.shape_id, p.transparency
            ));
            if i + 1 < doc.paster_data.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("\t]");
    }
    out.push_str(",\n\t\"Version\" : 1\n}");
    Ok(out)
}

/// 严格校验、编码并回读验证 V1 `.info` 字符串（对应官方 `Codec.encodeChecked`）。
pub fn encode_v1(stickers: &[Sticker]) -> Result<String, CodecError> {
    encode_v1_with_options(stickers, true)
}

pub fn encode_v1_with_options(
    stickers: &[Sticker],
    strict_palette: bool,
) -> Result<String, CodecError> {
    let doc = BlueprintDoc::from_stickers(stickers.to_vec());
    verify_v1(&doc, strict_palette)?;

    let text = format_doc_json(&doc)?;
    let body = text.as_bytes();
    let packet_len = body.len() + 5;
    if packet_len > MAX_INFO_CHARS * 3 / 4 {
        return Err(CodecError::InvalidFormat("蓝图文件体积超过 4MB 上限".to_string()));
    }

    let mut packet = Vec::with_capacity(packet_len);
    packet.extend_from_slice(&((body.len() + 1) as u32).to_le_bytes());
    packet.extend_from_slice(body);
    packet.push(0u8);

    let encoded = B64.encode(&packet);

    // 导出回读一致性校验
    let copy = decode_v1(&encoded)?;
    verify_v1(&copy, strict_palette)?;
    if copy.paster_data.len() != stickers.len() {
        return Err(CodecError::RoundTripMismatch("回读层数不一致".to_string()));
    }
    for (i, (a, b)) in stickers.iter().zip(copy.paster_data.iter()).enumerate() {
        if a != b {
            return Err(CodecError::RoundTripMismatch(format!(
                "第 {} 层回读字段不一致",
                i + 1
            )));
        }
    }
    Ok(encoded)
}

/// 解码任意合法 V1 `.info` 字符串。
pub fn decode_v1(encoded: &str) -> Result<BlueprintDoc, CodecError> {
    if encoded.len() > MAX_INFO_CHARS {
        return Err(CodecError::InvalidFormat(
            "请选择 4MB 以内的 .info 蓝图文件".to_string(),
        ));
    }
    let packet = B64
        .decode(encoded.trim())
        .map_err(|e| CodecError::Base64(e.to_string()))?;
    if packet.len() < 7 || *packet.last().unwrap_or(&1) != 0 {
        return Err(CodecError::InvalidFormat(
            "蓝图结尾零字节缺失或包体过短".to_string(),
        ));
    }
    let declared = u32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]) as usize;
    if declared != packet.len() - 4 {
        return Err(CodecError::InvalidFormat(format!(
            "蓝图长度头不匹配: declared={declared}, actual={}",
            packet.len() - 4
        )));
    }
    let text = std::str::from_utf8(&packet[4..packet.len() - 1])
        .map_err(|e| CodecError::Json(e.to_string()))?;
    let doc: BlueprintDoc =
        serde_json::from_str(text).map_err(|e| CodecError::Json(e.to_string()))?;
    check_doc(&doc)?;
    Ok(doc)
}

pub fn encode_v1_to_file(stickers: &[Sticker], path: &Path) -> Result<usize, CodecError> {
    let encoded = encode_v1(stickers)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, encoded.as_bytes())?;
    Ok(encoded.len())
}

pub fn decode_v1_from_file(path: &Path) -> Result<BlueprintDoc, CodecError> {
    let text = fs::read_to_string(path)?;
    decode_v1(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{SHAPE_ELLIPSE, SHAPE_RECT};

    #[test]
    fn test_decimal_formatting() {
        assert_eq!(format_decimal_v1(0.0).unwrap(), "0.0");
        assert_eq!(format_decimal_v1(1280.0).unwrap(), "1280.0");
        assert_eq!(format_decimal_v1(12.5).unwrap(), "12.5");
        assert_eq!(format_decimal_v1(0.0001).unwrap(), "0.0001");
        assert_eq!(format_decimal_v1(0.00001).unwrap(), "1.0000000000000001e-05");
    }

    #[test]
    fn test_roundtrip_and_bounds_rejection() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 512.3456, 388.125, 140.5, 96.25, 37, 28),
        ];
        let encoded = encode_v1(&stickers).unwrap();
        let decoded = decode_v1(&encoded).unwrap();
        assert_eq!(decoded.version, 1);
        assert_eq!(decoded.paster_data, stickers);

        // 越界贴纸必须被拒绝
        let bad = vec![Sticker {
            flip_type: 0,
            group_id: -1,
            paster_id: 364341,
            position_x: 1200.0,
            position_y: 0.0,
            rotation: 45,
            shape_id: SHAPE_RECT,
            size_x: 120.0,
            size_y: 120.0,
            transparency: 100,
        }];
        assert!(encode_v1(&bad).is_err());
    }
}

//! Pure-Rust bitmap preprocessing (Otsu binarization + connected-component segmentation)
//! with honest optional Tesseract CLI detection when installed on the host.
//!
//! Zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use std::fmt::Write as _;

/// Bounding box of a segmented dark region (text line, glyph cluster, or figure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionBox {
    pub x_min: usize,
    pub y_min: usize,
    pub x_max: usize,
    pub y_max: usize,
    pub pixel_count: usize,
}

impl RegionBox {
    pub const fn width(&self) -> usize {
        self.x_max.saturating_sub(self.x_min).saturating_add(1)
    }

    pub const fn height(&self) -> usize {
        self.y_max.saturating_sub(self.y_min).saturating_add(1)
    }
}

/// Result of analyzing an image bitmap in pure Rust.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapAnalysis {
    pub threshold: u8,
    pub dark_ratio_pct: usize,
    pub regions: Vec<RegionBox>,
}

/// Converts RGB/RGBA/CMYK/Grayscale raw pixel bytes into 8-bit grayscale luminance.
pub fn to_grayscale(data: &[u8], width: usize, height: usize, components: u8) -> Option<Vec<u8>> {
    let pixels = width.checked_mul(height)?;
    let comp = usize::from(components.max(1));
    let expected = pixels.checked_mul(comp)?;
    if data.len() < expected {
        return None;
    }
    let mut gray = Vec::with_capacity(pixels);
    for i in 0..pixels {
        let off = i * comp;
        let lum = match comp {
            3 | 4 => {
                let r = u32::from(data[off]);
                let g = u32::from(data[off + 1]);
                let b = u32::from(data[off + 2]);
                ((r * 77 + g * 150 + b * 29) >> 8) as u8
            }
            _ => data[off],
        };
        gray.push(lum);
    }
    Some(gray)
}

/// Computes Otsu's global adaptive binarization threshold on an 8-bit grayscale image.
pub fn otsu_threshold(gray: &[u8]) -> u8 {
    if gray.is_empty() {
        return 128;
    }
    let mut hist = [0u64; 256];
    for &px in gray {
        hist[usize::from(px)] += 1;
    }
    let total = gray.len() as f64;
    let mut sum_all = 0.0f64;
    for (i, &count) in hist.iter().enumerate() {
        sum_all = (i as f64).mul_add(count as f64, sum_all);
    }

    let mut sum_bg = 0.0f64;
    let mut w_bg = 0.0f64;
    let mut max_var = -1.0f64;
    let mut best = 128u8;

    for (t, &count) in hist.iter().enumerate() {
        w_bg += count as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg = (t as f64).mul_add(count as f64, sum_bg);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (sum_all - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let var = w_bg * w_fg * diff * diff;
        if var > max_var {
            max_var = var;
            best = t as u8;
        }
    }
    best
}

/// Binarizes grayscale pixels using Otsu thresholding and extracts 4-connected dark regions.
pub fn analyze_bitmap(gray: &[u8], width: usize, height: usize, min_pixels: usize) -> Option<BitmapAnalysis> {
    let total = width.checked_mul(height)?;
    if total == 0 || gray.len() < total {
        return None;
    }
    let threshold = otsu_threshold(gray);
    let mut dark = vec![false; total];
    let mut dark_count = 0usize;
    for i in 0..total {
        if gray[i] <= threshold {
            dark[i] = true;
            dark_count += 1;
        }
    }

    let mut visited = vec![false; total];
    let mut regions = Vec::new();
    let mut stack = Vec::new();

    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if !dark[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.push((x, y));
            let mut x_min = x;
            let mut y_min = y;
            let mut x_max = x;
            let mut y_max = y;
            let mut count = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                count += 1;
                if cx < x_min {
                    x_min = cx;
                }
                if cy < y_min {
                    y_min = cy;
                }
                if cx > x_max {
                    x_max = cx;
                }
                if cy > y_max {
                    y_max = cy;
                }
                let neighbors = [
                    cx.checked_sub(1).map(|nx| (nx, cy)),
                    (cx + 1 < width).then_some((cx + 1, cy)),
                    cy.checked_sub(1).map(|ny| (cx, ny)),
                    (cy + 1 < height).then_some((cx, cy + 1)),
                ];
                for n in neighbors.into_iter().flatten() {
                    let ni = n.1 * width + n.0;
                    if dark[ni] && !visited[ni] {
                        visited[ni] = true;
                        stack.push(n);
                    }
                }
            }
            if count >= min_pixels {
                regions.push(RegionBox {
                    x_min,
                    y_min,
                    x_max,
                    y_max,
                    pixel_count: count,
                });
            }
        }
    }

    let dark_ratio_pct = dark_count.saturating_mul(100) / total;
    Some(BitmapAnalysis {
        threshold,
        dark_ratio_pct,
        regions,
    })
}

/// Checks honestly whether the host environment provides `tesseract` for real OCR text extraction.
pub fn tesseract_available() -> bool {
    std::process::Command::new("tesseract")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Renders up to `max_pages` of a PDF via `pdftoppm` and extracts text via `tesseract`.
///
/// Cleans up its temporary directory before returning. Returns `Err(reason)` if tools are missing
/// or fail cleanly so callers can fall back to embedded image metadata.
pub fn ocr_pdf_with_tesseract(pdf_bytes: &[u8], max_pages: usize) -> Result<String, String> {
    if !tesseract_available() {
        return Err("tesseract is not installed".to_string());
    }
    let pages_cap = max_pages.clamp(1, 20);
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let work_dir = std::env::temp_dir().join(format!("axion_ocr_{pid}_{stamp}"));
    std::fs::create_dir_all(&work_dir)
        .map_err(|e| format!("failed to create OCR temp dir: {e}"))?;

    let result = (|| -> Result<String, String> {
        let pdf_path = work_dir.join("input.pdf");
        std::fs::write(&pdf_path, pdf_bytes)
            .map_err(|e| format!("failed to write temp PDF: {e}"))?;

        let prefix = work_dir.join("page");
        let last_page = pages_cap.to_string();
        let pdftoppm = std::process::Command::new("pdftoppm")
            .args(["-png", "-r", "150", "-f", "1", "-l", &last_page])
            .arg(&pdf_path)
            .arg(&prefix)
            .output()
            .map_err(|e| format!("pdftoppm failed to launch: {e}"))?;
        if !pdftoppm.status.success() {
            let stderr = String::from_utf8_lossy(&pdftoppm.stderr);
            return Err(format!("pdftoppm failed: {}", stderr.trim()));
        }

        let mut pngs: Vec<std::path::PathBuf> = std::fs::read_dir(&work_dir)
            .map_err(|e| format!("failed to list OCR pages: {e}"))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            })
            .collect();
        pngs.sort();
        if pngs.is_empty() {
            return Err("pdftoppm produced no page images".to_string());
        }

        let mut combined = String::new();
        for (i, png) in pngs.iter().enumerate() {
            let out = std::process::Command::new("tesseract")
                .arg(png)
                .arg("stdout")
                .args(["--psm", "3", "-l", "eng"])
                .output()
                .map_err(|e| format!("tesseract failed to launch: {e}"))?;
            if !out.status.success() {
                continue;
            }
            let page_text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !page_text.is_empty() {
                if !combined.is_empty() {
                    combined.push_str("\n\n");
                }
                let _ = write!(combined, "[page {}]\n{page_text}", i + 1);
            }
        }
        Ok(combined)
    })();

    let _ = std::fs::remove_dir_all(&work_dir);
    result
}

/// Runs local `tesseract` OCR on a standalone image (`png`/`jpg`/`webp`/`bmp`).
pub fn ocr_image_with_tesseract(image_bytes: &[u8], ext: &str) -> Result<String, String> {
    if !tesseract_available() {
        return Err("tesseract is not installed".to_string());
    }
    let safe_ext = match ext.to_ascii_lowercase().as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" => ext.to_ascii_lowercase(),
        _ => "png".to_string(),
    };
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let work_dir = std::env::temp_dir().join(format!("axion_img_ocr_{pid}_{stamp}"));
    std::fs::create_dir_all(&work_dir)
        .map_err(|e| format!("failed to create image OCR temp dir: {e}"))?;

    let result = (|| -> Result<String, String> {
        let img_path = work_dir.join(format!("input.{safe_ext}"));
        std::fs::write(&img_path, image_bytes)
            .map_err(|e| format!("failed to write temp image: {e}"))?;
        let out = std::process::Command::new("tesseract")
            .arg(&img_path)
            .arg("stdout")
            .args(["--psm", "3", "-l", "eng"])
            .output()
            .map_err(|e| format!("tesseract failed to launch: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!("tesseract failed: {}", stderr.trim()));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    })();

    let _ = std::fs::remove_dir_all(&work_dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otsu_and_connected_components_segment_two_glyph_boxes() {
        // 12x6 white (255) canvas with two dark (10) 2x2 blocks.
        let mut gray = vec![255u8; 12 * 6];
        for y in 1..=2 {
            for x in 1..=2 {
                gray[y * 12 + x] = 10;
            }
            for x in 7..=8 {
                gray[y * 12 + x] = 10;
            }
        }
        let analysis = analyze_bitmap(&gray, 12, 6, 3);
        let Some(a) = analysis else {
            panic!("expected Some(BitmapAnalysis)");
        };
        assert!(a.threshold >= 10 && a.threshold < 255);
        assert_eq!(a.regions.len(), 2);
        assert_eq!(a.regions[0].pixel_count, 4);
        assert_eq!(a.regions[1].pixel_count, 4);
    }
}

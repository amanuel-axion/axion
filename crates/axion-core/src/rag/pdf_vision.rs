//! Pure-Rust PDF embedded `/Subtype /Image` `XObject` extractor & PNG predictor decoder.
//!
//! Zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use crate::rag::inflate::inflate_zlib;

const MAX_IMAGE_STREAM_BYTES: usize = 16 * 1024 * 1024;

/// Image compression/encoding filter detected on a PDF Image `XObject`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfImageFilter {
    JpegDct,
    Flate,
    CcittFax,
    Other,
}

/// Extracted embedded image metadata and decoded bytes (when Flate/JPEG).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfEmbeddedImage {
    /// 1-indexed figure identifier within the document.
    pub fig_index: usize,
    pub width: usize,
    pub height: usize,
    pub bits_per_component: u8,
    pub components: u8,
    pub filter: PdfImageFilter,
    /// Raw JPEG bytes for `JpegDct`, or unpredicted pixel bytes for `Flate`.
    pub data: Vec<u8>,
}

impl PdfEmbeddedImage {
    /// Stable citation label such as `page1:fig_1`.
    pub fn citation(&self, page: usize) -> String {
        format!("page{page}:fig_{}", self.fig_index)
    }
}

/// Summary of PDF page text vs. embedded image presence for scanned-PDF detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfVisionReport {
    pub images: Vec<PdfEmbeddedImage>,
    pub text_len: usize,
    pub is_likely_scanned: bool,
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| from + rel)
}

fn parse_dict_usize(dict: &str, key: &str) -> Option<usize> {
    let idx = dict.find(key)?;
    let rest = dict[idx + key.len()..].trim_start();
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<usize>().ok()
}

/// Reverses PNG row predictors (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth) in pure Rust.
pub fn unfilter_png_rows(raw: &[u8], row_bytes: usize, bpp: usize) -> Option<Vec<u8>> {
    if row_bytes == 0 {
        return None;
    }
    let stride = row_bytes.checked_add(1)?;
    if !raw.len().is_multiple_of(stride) {
        return None;
    }
    let rows = raw.len() / stride;
    let mut out = vec![0u8; rows.checked_mul(row_bytes)?];
    let step = bpp.max(1);

    for r in 0..rows {
        let src_start = r * stride;
        let filter = *raw.get(src_start)?;
        let src_row = raw.get(src_start + 1..src_start + stride)?;
        let dst_start = r * row_bytes;
        for c in 0..row_bytes {
            let x = src_row[c];
            let left = if c >= step {
                out[dst_start + c - step]
            } else {
                0
            };
            let up = if r > 0 {
                out[dst_start - row_bytes + c]
            } else {
                0
            };
            let up_left = if r > 0 && c >= step {
                out[dst_start - row_bytes + c - step]
            } else {
                0
            };
            let val = match filter {
                0 => x,
                1 => x.wrapping_add(left),
                2 => x.wrapping_add(up),
                3 => x.wrapping_add(u16::midpoint(u16::from(left), u16::from(up)) as u8),
                4 => x.wrapping_add(paeth_predictor(left, up, up_left)),
                _ => return None,
            };
            out[dst_start + c] = val;
        }
    }
    Some(out)
}

const fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Extracts all `/Subtype /Image` `XObjects` from a PDF and flags likely scanned documents.
pub fn extract_pdf_images(bytes: &[u8], extracted_text_len: usize) -> PdfVisionReport {
    let mut images = Vec::new();
    let mut pos = 0usize;

    while let Some(stream_pos) = find_subslice(bytes, b"stream", pos) {
        let dict_start = stream_pos.saturating_sub(512);
        let dict_bytes = &bytes[dict_start..stream_pos];
        let dict = String::from_utf8_lossy(dict_bytes);

        let mut data_start = stream_pos + 6;
        if bytes.get(data_start) == Some(&b'\r') {
            data_start += 1;
        }
        if bytes.get(data_start) == Some(&b'\n') {
            data_start += 1;
        }
        let Some(end_pos) = find_subslice(bytes, b"endstream", data_start) else {
            break;
        };
        let mut data_end = end_pos;
        if data_end > data_start && bytes.get(data_end - 1) == Some(&b'\n') {
            data_end -= 1;
        }
        if data_end > data_start && bytes.get(data_end - 1) == Some(&b'\r') {
            data_end -= 1;
        }

        if dict.contains("/Subtype") && dict.contains("/Image") {
            let width = parse_dict_usize(&dict, "/Width").unwrap_or(0);
            let height = parse_dict_usize(&dict, "/Height").unwrap_or(0);
            let bpc = parse_dict_usize(&dict, "/BitsPerComponent")
                .and_then(|v| u8::try_from(v).ok())
                .unwrap_or(8);
            let components: u8 = if dict.contains("/DeviceRGB") {
                3
            } else if dict.contains("/DeviceCMYK") {
                4
            } else {
                1
            };
            let filter = if dict.contains("/DCTDecode") {
                PdfImageFilter::JpegDct
            } else if dict.contains("/FlateDecode") {
                PdfImageFilter::Flate
            } else if dict.contains("/CCITTFaxDecode") {
                PdfImageFilter::CcittFax
            } else {
                PdfImageFilter::Other
            };
            let raw_stream = &bytes[data_start..data_end];
            let predictor = parse_dict_usize(&dict, "/Predictor").unwrap_or(1);

            let data = match filter {
                PdfImageFilter::Flate => {
                    inflate_zlib(raw_stream, MAX_IMAGE_STREAM_BYTES).map_or_else(Vec::new, |dec| {
                        if predictor >= 10 && width > 0 {
                            let row_bytes = width
                                .saturating_mul(usize::from(components))
                                .saturating_mul(usize::from(bpc))
                                .div_ceil(8);
                            let bpp = usize::from(components)
                                .saturating_mul(usize::from(bpc))
                                .div_ceil(8)
                                .max(1);
                            unfilter_png_rows(&dec, row_bytes, bpp).unwrap_or(dec)
                        } else {
                            dec
                        }
                    })
                }
                PdfImageFilter::JpegDct | PdfImageFilter::CcittFax | PdfImageFilter::Other => raw_stream.to_vec(),
            };

            images.push(PdfEmbeddedImage {
                fig_index: images.len() + 1,
                width,
                height,
                bits_per_component: bpc,
                components,
                filter,
                data,
            });
        }

        pos = end_pos + 9;
    }

    let is_likely_scanned = extracted_text_len < 30 && !images.is_empty();
    PdfVisionReport {
        images,
        text_len: extracted_text_len,
        is_likely_scanned,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_jpeg_image_xobject_and_flags_scanned() {
        let pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /`XObject` /Subtype /Image /Width 640 /Height 480 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length 4 >>\nstream\n\xff\xd8\xff\xe0\nendstream\nendobj\n";
        let report = extract_pdf_images(pdf, 0);
        assert!(report.is_likely_scanned);
        assert_eq!(report.images.len(), 1);
        let img = &report.images[0];
        assert_eq!(img.width, 640);
        assert_eq!(img.height, 480);
        assert_eq!(img.components, 3);
        assert_eq!(img.filter, PdfImageFilter::JpegDct);
        assert_eq!(img.citation(1), "page1:fig_1");
        assert_eq!(img.data, vec![0xff, 0xd8, 0xff, 0xe0]);
    }

    #[test]
    fn unfilters_png_sub_and_up_rows() {
        // Row 0: filter=1 (Sub), [10, 5, 3] -> [10, 15, 18]
        // Row 1: filter=2 (Up),  [1, 2, 3]  -> [11, 17, 21]
        let raw = [1u8, 10, 5, 3, 2, 1, 2, 3];
        let out = unfilter_png_rows(&raw, 3, 1);
        assert_eq!(out, Some(vec![10, 15, 18, 11, 17, 21]));
    }
}

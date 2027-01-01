//! Human-like mouse trajectory (cubic Bezier) and Unicode typing cadence math.

/// A 2D desktop screen coordinate in pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// Generates a natural cubic Bezier mouse path between `start` and `end`.
#[allow(clippy::suboptimal_flops, dead_code)]
pub fn cubic_bezier_path(start: Point, end: Point, steps: usize) -> Vec<Point> {
    let n = steps.max(2);
    let dx = f64::from(end.x - start.x);
    let dy = f64::from(end.y - start.y);
    let c1 = (
        f64::from(start.x) + dx * 0.25 - dy * 0.08,
        f64::from(start.y) + dy * 0.25 + dx * 0.08,
    );
    let c2 = (
        f64::from(start.x) + dx * 0.78 + dy * 0.05,
        f64::from(start.y) + dy * 0.78 - dx * 0.05,
    );

    let mut path = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let raw_t = (i as f64) / (n as f64);
        // Smoothstep velocity easing
        let t = raw_t * raw_t * (3.0 - 2.0 * raw_t);
        let inv = 1.0 - t;
        let x = inv * inv * inv * f64::from(start.x)
            + 3.0 * inv * inv * t * c1.0
            + 3.0 * inv * t * t * c2.0
            + t * t * t * f64::from(end.x);
        let y = inv * inv * inv * f64::from(start.y)
            + 3.0 * inv * inv * t * c1.1
            + 3.0 * inv * t * t * c2.1
            + t * t * t * f64::from(end.y);
        path.push(Point {
            x: x.round() as i32,
            y: y.round() as i32,
        });
    }
    path
}

/// Deterministic per-keystroke cadence jitter in milliseconds (`25..=65` ms).
#[allow(dead_code)]
pub fn keystroke_delay_ms(index: usize, ch: char) -> u64 {
    let base = 25u64;
    let mix = (index as u64)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(u64::from(ch as u32));
    base + (mix % 41)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bezier_path_starts_and_ends_exact() {
        let start = Point { x: 100, y: 200 };
        let end = Point { x: 900, y: 600 };
        let path = cubic_bezier_path(start, end, 24);
        assert_eq!(path.first().copied(), Some(start));
        assert_eq!(path.last().copied(), Some(end));
        assert_eq!(path.len(), 25);
    }

    #[test]
    fn keystroke_cadence_stays_within_human_bounds() {
        for (i, ch) in "axion-win-bridge".chars().enumerate() {
            let ms = keystroke_delay_ms(i, ch);
            assert!((25..=65).contains(&ms));
        }
    }
}

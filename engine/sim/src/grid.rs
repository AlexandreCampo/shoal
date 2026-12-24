//! Uniform grid for neighbour queries (collisions, neighbour counts, messages).
//!
//! Rebuilt from scratch each time with a counting sort, which is cheaper than
//! maintaining it incrementally for a few dozen to a few thousand robots.

pub struct Grid {
    inv: f64,
    half: f64,
    nx: usize,
    start: Vec<u32>,
    cursor: Vec<u32>,
    items: Vec<u32>,
    cells: Vec<u32>,
}

impl Grid {
    /// A grid covering the square [-half_extent, half_extent]² with cells of the given size.
    pub fn new(half_extent: f64, cell: f64) -> Grid {
        let nx = ((2.0 * half_extent / cell).ceil() as usize).max(1);
        Grid {
            inv: 1.0 / cell,
            half: half_extent,
            nx,
            start: vec![0; nx * nx + 1],
            cursor: vec![0; nx * nx],
            items: Vec::new(),
            cells: Vec::new(),
        }
    }

    #[inline]
    fn coord(&self, v: f64) -> usize {
        let c = ((v + self.half) * self.inv).floor();
        if c < 0.0 {
            0
        } else {
            (c as usize).min(self.nx - 1)
        }
    }

    pub fn rebuild(&mut self, xs: &[f64], ys: &[f64]) {
        let n = xs.len();
        let ncell = self.nx * self.nx;
        self.cells.clear();
        for s in self.start.iter_mut() {
            *s = 0;
        }
        for i in 0..n {
            let c = self.coord(ys[i]) * self.nx + self.coord(xs[i]);
            self.cells.push(c as u32);
            self.start[c + 1] += 1;
        }
        for c in 0..ncell {
            self.start[c + 1] += self.start[c];
        }
        self.cursor.copy_from_slice(&self.start[..ncell]);
        self.items.clear();
        self.items.resize(n, 0);
        for i in 0..n {
            let c = self.cells[i] as usize;
            self.items[self.cursor[c] as usize] = i as u32;
            self.cursor[c] += 1;
        }
    }

    /// Call `f` with the index of every point whose cell overlaps the square of
    /// half-width `r` around (x, y). The caller checks the actual distance.
    #[inline]
    pub fn for_each<F: FnMut(usize)>(&self, x: f64, y: f64, r: f64, mut f: F) {
        let (x0, x1) = (self.coord(x - r), self.coord(x + r));
        let (y0, y1) = (self.coord(y - r), self.coord(y + r));
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                let c = cy * self.nx + cx;
                for k in self.start[c]..self.start[c + 1] {
                    f(self.items[k as usize] as usize);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn matches_brute_force() {
        let mut rng = Rng::new(1);
        let n = 300;
        let xs: Vec<f64> = (0..n).map(|_| rng.range(-1.2, 1.2)).collect();
        let ys: Vec<f64> = (0..n).map(|_| rng.range(-1.2, 1.2)).collect();
        // points outside the extent on purpose: they must still be found
        let mut grid = Grid::new(1.0, 0.15);
        grid.rebuild(&xs, &ys);
        for &radius in &[0.07, 0.15, 0.35] {
            for i in 0..n {
                let mut found: Vec<usize> = Vec::new();
                grid.for_each(xs[i], ys[i], radius, |j| {
                    let d2 = (xs[j] - xs[i]).powi(2) + (ys[j] - ys[i]).powi(2);
                    if j != i && d2 <= radius * radius {
                        found.push(j);
                    }
                });
                found.sort();
                let brute: Vec<usize> = (0..n)
                    .filter(|&j| {
                        j != i
                            && (xs[j] - xs[i]).powi(2) + (ys[j] - ys[i]).powi(2) <= radius * radius
                    })
                    .collect();
                assert_eq!(found, brute);
            }
        }
    }

    #[test]
    fn empty_and_single() {
        let mut grid = Grid::new(1.0, 0.2);
        grid.rebuild(&[], &[]);
        let mut count = 0;
        grid.for_each(0.0, 0.0, 0.5, |_| count += 1);
        assert_eq!(count, 0);
        grid.rebuild(&[0.1], &[0.1]);
        grid.for_each(0.0, 0.0, 0.5, |_| count += 1);
        assert_eq!(count, 1);
    }
}

//! A signed involution on dense coefficients. A pair has one optimizer coordinate, a fixed coefficient has one,
//! and a coefficient equal to its negative is zero.
pub type Axis = Vec<(usize, f64)>;

pub fn pairs(n: usize) -> Axis {
    assert_eq!(n % 2, 0);
    (0..n).map(|i| (i ^ 1, 1.)).collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ties {
    pub slots: Axis,
}

impl Ties {
    /// Append a row-major matrix. A column for the bias has even parity.
    pub fn matrix(&mut self, rows: &Axis, columns: &Axis) {
        let start = self.slots.len();
        for &(r, a) in rows {
            for &(c, b) in columns {
                self.slots.push((start + r * columns.len() + c, a * b));
            }
        }
    }

    pub fn independent(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, &(j, s))| (i < j || (i == j && s > 0.)).then_some((i, j, s)))
    }

    pub fn enforce(&self, x: &mut [f64]) {
        assert_eq!(self.slots.len(), x.len());
        for (i, &(j, s)) in self.slots.iter().enumerate() {
            if i < j {
                x[j] = s * x[i];
            }
            if i == j && s < 0. {
                x[i] = 0.;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_mirror() {
        let mut t = Ties::default();
        t.matrix(
            &vec![(0, 1.), (1, -1.)],
            &vec![(0, 1.), (1, -1.), (3, 1.), (2, 1.)],
        );
        let mut x = [1., 2., 3., 4., 5., 6., 7., 8.];
        t.enforce(&mut x);
        assert_eq!(x, [1., 0., 3., 3., 0., 6., 7., -7.]);
        assert_eq!(t.independent().count(), 4);
    }
}

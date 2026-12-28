//! Degree-2 extension `F_p[u] / (u^2 - 7)` of Goldilocks with delayed reduction.
//!
//! Follows the design principles of [`super`]: the type records the representation, and
//! nothing is reduced until [`reduce_u64`](Goldilocks2::reduce_u64) is called:
//!
//! - `(x * w + y).reduce_u64()` reduces once per coordinate. Put the operand that is fixed in
//!   a loop on the right, so that it is multiplied by `7` only once.
//! - `acc += x * y` does not reduce at all. Sum into [`Acc2`], or into `Goldilocks2<Acc>` if
//!   `y` is in the base field. [`sum_of_products`] does this for slices.

use core::ops::{Add, AddAssign, Mul, Sub};

use super::{Acc, Goldilocks, GoldilocksReduce};

const NONRESIDUE: Goldilocks = Goldilocks(7);

/// Element `c0 + c1 * u` with `u^2 = 7`, whose coordinates have representation `T`.
#[derive(Copy, Clone, Default)]
pub struct Goldilocks2<T: GoldilocksReduce = u64> {
    pub c0: Goldilocks<T>,
    pub c1: Goldilocks<T>,
}

/// `a * b + c`, not evaluated yet. If it is reduced, the factor `7` is cheapest on `b`. If it
/// is added to an [`Acc2`], it is cheapest at the end of the sum.
#[derive(Copy, Clone)]
pub struct MulAdd2 {
    a: Goldilocks2,
    b: Goldilocks2,
    c: Goldilocks2,
}

/// Delayed-reduction accumulator for sums of up to `2^31 - 1` [`MulAdd2`].
#[derive(Copy, Clone, Default)]
pub struct Acc2 {
    c0: Goldilocks<Acc>,
    c0_div_7: Goldilocks<Acc>,
    c1: Goldilocks<Acc>,
}

impl<T: GoldilocksReduce> Goldilocks2<T> {
    #[inline]
    pub const fn new(c0: Goldilocks<T>, c1: Goldilocks<T>) -> Self {
        Self { c0, c1 }
    }

    #[inline]
    pub fn reduce_u64(self) -> Goldilocks2 {
        Goldilocks2::new(self.c0.reduce_u64(), self.c1.reduce_u64())
    }
}

impl MulAdd2 {
    #[inline]
    pub fn reduce_u64(self) -> Goldilocks2 {
        let Self { a, b, c } = self;
        let c0 = (a.c0 * b.c0 + c.c0).reduce_sum(a.c1 * (b.c1 * NONRESIDUE));
        let c1 = (a.c0 * b.c1 + c.c1).reduce_sum(a.c1 * b.c0);
        Goldilocks2::new(c0, c1)
    }
}

impl Acc2 {
    #[inline]
    pub fn reduce_u64(self) -> Goldilocks2 {
        Goldilocks2::new(self.c0 + self.c0_div_7 * NONRESIDUE, self.c1).reduce_u64()
    }
}

/// `Σ a * b`. Unrolled and with two independent sums, to spend less time on the loop itself
/// and on waiting for the previous term.
///
/// # Panics
///
/// If `a` and `b` differ in length.
#[inline]
pub fn sum_of_products<B: Copy, A>(a: &[Goldilocks2], b: &[B]) -> A
where
    Goldilocks2: Mul<B>,
    A: Copy + Default + AddAssign + AddAssign<<Goldilocks2 as Mul<B>>::Output>,
{
    assert_eq!(a.len(), b.len());
    let ((a, a_tail), (b, b_tail)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [A::default(); 2];
    for (a, b) in a.iter().zip(b) {
        for i in 0..4 {
            acc[i % 2] += a[i] * b[i];
        }
    }
    let [mut acc, odd] = acc;
    for (&a, &b) in a_tail.iter().zip(b_tail) {
        acc += a * b;
    }
    acc += odd;
    acc
}

impl Add for Goldilocks2 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1)
    }
}

impl Sub for Goldilocks2 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.c0 - rhs.c0, self.c1 - rhs.c1)
    }
}

/// Extension × base.
impl<T: GoldilocksReduce, U: GoldilocksReduce> Mul<Goldilocks<U>> for Goldilocks2<T> {
    type Output = Goldilocks2<u128>;

    #[inline]
    fn mul(self, rhs: Goldilocks<U>) -> Goldilocks2<u128> {
        let rhs = rhs.reduce_u64();
        Goldilocks2::new(self.c0 * rhs, self.c1 * rhs)
    }
}

/// Extension × extension.
impl<T: GoldilocksReduce, U: GoldilocksReduce> Mul<Goldilocks2<U>> for Goldilocks2<T> {
    type Output = MulAdd2;

    #[inline]
    fn mul(self, rhs: Goldilocks2<U>) -> MulAdd2 {
        MulAdd2 {
            a: self.reduce_u64(),
            b: rhs.reduce_u64(),
            c: Goldilocks2::default(),
        }
    }
}

impl Add<Goldilocks2> for Goldilocks2<u128> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Goldilocks2) -> Self {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1)
    }
}

impl Add<Goldilocks2> for MulAdd2 {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: Goldilocks2) -> Self {
        self.c = self.c + rhs;
        self
    }
}

impl<T: GoldilocksReduce> AddAssign<Goldilocks2<T>> for Goldilocks2<Acc>
where
    Goldilocks<Acc>: AddAssign<Goldilocks<T>>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Goldilocks2<T>) {
        self.c0 += rhs.c0;
        self.c1 += rhs.c1;
    }
}

impl AddAssign<MulAdd2> for Acc2 {
    #[inline]
    fn add_assign(&mut self, MulAdd2 { a, b, c }: MulAdd2) {
        self.c0 += a.c0 * b.c0 + c.c0;
        self.c0_div_7 += a.c1 * b.c1;
        self.c1 += a.c0 * b.c1 + c.c1;
        self.c1 += a.c1 * b.c0;
    }
}

impl AddAssign for Acc2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.c0 += rhs.c0;
        self.c0_div_7 += rhs.c0_div_7;
        self.c1 += rhs.c1;
    }
}

#[cfg(test)]
mod tests {
    use proptest::{collection::vec, prelude::*};

    use super::{super::MODULUS, *};

    const EDGES: [u64; 7] = [
        0,
        1,
        u32::MAX as u64,
        MODULUS - 1,
        MODULUS,
        MODULUS + 1,
        u64::MAX,
    ];

    type Raw = [u64; 2];

    fn elem([c0, c1]: Raw) -> Goldilocks2 {
        Goldilocks2::new(Goldilocks(c0), Goldilocks(c1))
    }

    fn canonical(x: Goldilocks2) -> Raw {
        [x.c0.reduce_fully(), x.c1.reduce_fully()]
    }

    /// `Σ a * b + c` in integers modulo `p`.
    fn reference(terms: &[(Raw, Raw)], c: Raw) -> Raw {
        let p = u128::from(MODULUS);
        let mul = |a: u64, b: u64| u128::from(a) * u128::from(b) % p;
        let start = c.map(|c| u128::from(c) % p);
        let sum = terms.iter().fold(start, |[c0, c1], (a, b)| {
            [
                (c0 + mul(a[0], b[0]) + 7 * mul(a[1], b[1])) % p,
                (c1 + mul(a[0], b[1]) + mul(a[1], b[0])) % p,
            ]
        });
        sum.map(|x| x as u64)
    }

    fn check(terms: &[(Raw, Raw)], c: Raw) {
        let (a, b): (Vec<_>, Vec<_>) = terms.iter().map(|&(a, b)| (elem(a), elem(b))).unzip();
        let mut acc: Acc2 = sum_of_products(&a, &b);
        acc += elem([0, 0]) * elem([0, 0]) + elem(c);
        assert_eq!(canonical(acc.reduce_u64()), reference(terms, c));

        let base: Vec<_> = b.iter().map(|b| b.c0).collect();
        let base_terms: Vec<_> = terms.iter().map(|&(a, b)| (a, [b[0], 0])).collect();
        let acc: Goldilocks2<Acc> = sum_of_products(&a, &base);
        assert_eq!(canonical(acc.reduce_u64()), reference(&base_terms, [0, 0]));

        for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
            let expected = reference(&terms[i..=i], c);
            assert_eq!(canonical((a * b + elem(c)).reduce_u64()), expected);
            let expected = reference(&base_terms[i..=i], c);
            assert_eq!(canonical((a * b.c0 + elem(c)).reduce_u64()), expected);
            assert_eq!(canonical((a - b) + b), canonical(a));
        }
    }

    #[test]
    fn edge_cases() {
        for a in EDGES {
            for b in EDGES {
                for c in EDGES {
                    let terms = EDGES.map(|d| ([a, b], [c, d]));
                    check(&terms, [a, b]);
                }
            }
        }
        check(&[([u64::MAX; 2], [u64::MAX; 2]); 500], [u64::MAX; 2]);
    }

    proptest! {
        #[test]
        fn matches_reference(terms in vec(any::<(Raw, Raw)>(), 0..20), c: Raw) {
            check(&terms, c);
        }
    }
}

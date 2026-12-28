//! # Design principles
//!
//! - **Let input requirements drive reduction.** The type records the value's
//!   representation. Operations reduce operands to `u64` when they need that
//!   representation and return naturally wide results unreduced.
//! - **Place reductions where they minimize total work.**
//! - **The compiler can infer shared reductions if functions are inlined**
//! - **Canonicalize only when a unique representation is required**, such as
//!   for comparison, hashing, or serialization.
mod ark_compat;
pub mod ext2;

use core::{
    fmt::{self, Debug, Formatter},
    hash::{Hash, Hasher},
    ops::{Add, AddAssign, Mul, Neg, Sub},
};

// Reexport ark compat
pub use ark_compat::Field64;
use zeroize::Zeroize;

/// Goldilocks prime modulus `p = 2^64 - 2^32 + 1`.
pub const MODULUS: u64 = 0xffff_ffff_0000_0001;

/// `EPSILON = 2^32 - 1 = 2^64 - p` (so `2^64 ≡ EPSILON (mod p)`).
pub const EPSILON: u64 = 0xffff_ffff;

const GENERATOR: Goldilocks = Goldilocks(7);
const TWO_ADICITY: u32 = 32;
// primitive 2^32 root
const TWO_ADIC_ROOT: Goldilocks = Goldilocks(reduce_u128_to_u64(const_pow(
    GENERATOR.0,
    (MODULUS - 1) >> TWO_ADICITY,
)));

/// Representation-parameterized Goldilocks prime field element (`p = 2^64 - 2^32 + 1`).
///
/// - `Goldilocks<u64>`: non-canonical `[0, 2^64)` storage form; boundaries
///   that require uniqueness lazily canonicalize via [`Goldilocks::reduce_fully`].
/// - `Goldilocks<u128>`: unreduced 128-bit intermediate (`a * b`, with room for up to
///   two `u64` additions before a single reduction: `(2^64-1)^2 + 2(2^64-1) = 2^128-1`).
///
/// Operations that need 64-bit operands reduce them on the way in, so wide values can
/// be passed straight to them. Each use of a wide value reduces it again: the optimizer
/// merges repeated uses within one function, but to reuse a wide value across function
/// calls or loops, call [`Goldilocks::reduce_u64`] once and reuse the result.
///
/// Multiplication always returns the unreduced `u128` form. [`Field64`] is the arkworks
/// field type, whose operations reduce back to `u64`.
#[derive(Copy, Clone, Default, Zeroize)]
#[repr(transparent)]
pub struct Goldilocks<T: GoldilocksReduce = u64>(T);

/// Delayed-reduction accumulator for sums of up to `2^32 - 2` 128-bit products.
///
/// `hi` counts the carries out of `lo`. `2^128 ≡ -2^32` and `2^96 ≡ -1 (mod p)`, so they
/// reduce together with the top 32 bits of `lo`, at the cost of a single product.
///
/// Without a carry flag it is cheaper to let `hi` add up the top 32 bits of the products
/// instead, see `HAS_CARRY_FLAG`.
#[derive(Copy, Clone, Debug, Default)]
pub struct Acc {
    lo: u128,
    hi: u64,
}

const HAS_CARRY_FLAG: bool = !cfg!(target_arch = "wasm32");

/// Backing representation of a [`Goldilocks`] element: how to bring it down to
/// non-canonical 64-bit storage form (`[0, 2^64)`).
pub trait GoldilocksReduce: Copy {
    /// Reduce into non-canonical 64-bit storage form `Goldilocks<u64>` (`[0, 2^64)`).
    fn reduce_u64(self) -> Goldilocks<u64>;
}

impl GoldilocksReduce for u64 {
    #[inline]
    fn reduce_u64(self) -> Goldilocks<u64> {
        Goldilocks(self)
    }
}

impl GoldilocksReduce for u128 {
    #[inline]
    fn reduce_u64(self) -> Goldilocks<u64> {
        Goldilocks(reduce_u128_to_u64(self))
    }
}

impl GoldilocksReduce for Acc {
    #[inline]
    fn reduce_u64(self) -> Goldilocks<u64> {
        let hi = (self.lo >> 64) as u64;
        // The sum divided by `2^96`. Below `MODULUS` for up to `2^32 - 2` products.
        let hi_hi = if HAS_CARRY_FLAG {
            (hi >> 32) | (self.hi << 32)
        } else {
            // `self.hi` lacks the carries out of the low 96 bits, which are fewer than `2^32`.
            self.hi + ((hi >> 32).wrapping_sub(self.hi) & EPSILON)
        };
        Goldilocks(reduce_limbs(self.lo as u64, hi, hi_hi))
    }
}

// ── Core Goldilocks arithmetic ──────────────────────────────────────────────

#[inline]
#[cold]
const fn cold_path() {}

/// `x - EPSILON`, for corrections that are needed about once in `2^32` times.
///
/// Out of line, so that the compiler branches around the call. It would otherwise compute the
/// correction every time, and the instruction count is what limits throughput. On wasm, the
/// call costs more than it saves.
#[cfg_attr(target_arch = "wasm32", inline)]
#[cfg_attr(not(target_arch = "wasm32"), cold, inline(never))]
const fn rare_sub_epsilon(x: u64) -> u64 {
    cold_path();
    x.wrapping_sub(EPSILON)
}

/// `x + EPSILON`, see [`rare_sub_epsilon`].
#[cfg_attr(target_arch = "wasm32", inline)]
#[cfg_attr(not(target_arch = "wasm32"), cold, inline(never))]
const fn rare_add_epsilon(x: u64) -> u64 {
    cold_path();
    x.wrapping_add(EPSILON)
}

/// Multiplication-free reduction of any `u128` into non-canonical `[0, 2^64)`.
#[inline]
const fn reduce_u128_to_u64(x: u128) -> u64 {
    // Splits `x = lo + hi_lo * 2^64 + hi_hi * 2^96` and applies:
    // - `2^96 ≡ -1 (mod p)` → `t0 = lo - hi_hi` (borrow prob < 2^-33)
    // - `2^64 ≡ 2^32 - 1 (mod p)` → `t1 = (hi_lo << 32) - hi_lo` (shift + sub, no mul)
    //
    // NOTES:
    // - reduce_delayed gets compiled to the wrong instructions on WASM that why we fallback to direct reduction
    // - for a small set of values reduce_direct and reduce_delayed have different non-canonical representation
    #[cfg(target_arch = "wasm32")]
    {
        reduce_direct(x)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        reduce_delayed(x)
    }
}

#[inline]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const fn reduce_delayed(x: u128) -> u64 {
    let hi = (x >> 64) as u64;
    reduce_limbs(x as u64, hi, hi >> 32)
}

/// Reduce `lo + (hi mod 2^32) * 2^64 + hi_hi * 2^96` for `hi_hi < MODULUS`.
#[inline]
const fn reduce_limbs(lo: u64, hi: u64, hi_hi: u64) -> u64 {
    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        t0 = rare_sub_epsilon(t0);
    }
    // Masking after the branch lets it merge into the subtraction, which shortens the latency
    // chain by 1.
    let hi_lo = hi & EPSILON;
    let t1 = (hi_lo << 32) - hi_lo;
    let (res, carry) = t0.overflowing_add(t1);
    // On carry `res <= 2^64 - 2^33`, so this does not overflow.
    res.wrapping_add(carry as u64 * EPSILON)
}

#[inline]
#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
const fn reduce_direct(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_lo = hi & 0xffff_ffff;
    let hi_hi = hi >> 32;

    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        cold_path();
        t0 -= EPSILON; // Safe: borrow implies lo < hi_hi < 2^32, so t0 >= p.
    }

    let t1 = (hi_lo << 32) - hi_lo;
    let (res, carry) = t0.overflowing_add(t1);
    // Max t0 + t1 = 2^65 - 2^33, so on carry `res <= 2^64 - 2^33` and `res + EPSILON < p`.
    if carry {
        res + EPSILON
    } else {
        res
    }
}

/// 64x64 -> 128-bit widening multiplication.
#[inline]
const fn widening_mul(a: u64, b: u64) -> u128 {
    #[cfg(target_arch = "wasm32")]
    {
        widening_mul_manual(a, b)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        a as u128 * b as u128
    }
}

/// 64-bit squaring -> 128-bit.
#[inline]
const fn widening_square(a: u64) -> u128 {
    #[cfg(target_arch = "wasm32")]
    {
        widening_square_manual(a)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        a as u128 * a as u128
    }
}

/// Manual 64x64 -> 128-bit widening multiplication for `wasm32` (avoids `__multi3`).
#[inline]
#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
const fn widening_mul_manual(a: u64, b: u64) -> u128 {
    let a_lo = a & 0xffff_ffff;
    let a_hi = a >> 32;
    let b_lo = b & 0xffff_ffff;
    let b_hi = b >> 32;

    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;

    let mid = (ll >> 32) + (lh & 0xffff_ffff) + (hl & 0xffff_ffff);
    let lo = (ll & 0xffff_ffff) | (mid << 32);
    let hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
    (lo as u128) | ((hi as u128) << 64)
}

/// Manual 64-bit squaring -> 128-bit for `wasm32` (3 `u64` multiplies instead of 4).
#[inline]
#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
const fn widening_square_manual(a: u64) -> u128 {
    let lo = a & 0xffff_ffff;
    let hi = a >> 32;
    let ll = lo * lo;
    let lh = lo * hi;
    let hh = hi * hi;

    let middle = lh + (ll >> 33);
    let prod_hi = hh + (middle >> 31);
    let prod_lo = ll.wrapping_add(lh << 33);
    (prod_lo as u128) | ((prod_hi as u128) << 64)
}

/// `base^n` as an unreduced product, by square-and-multiply. Variable time in `n`.
///
/// Works on raw integers because trait methods can't be called in `const` contexts.
#[inline]
const fn const_pow(mut base: u64, mut n: u64) -> u128 {
    let mut acc = 1;
    while n > 0 {
        if n & 1 == 1 {
            acc = widening_mul(reduce_u128_to_u64(acc), base);
        }
        base = reduce_u128_to_u64(widening_square(base));
        n >>= 1;
    }
    acc
}

impl<T: GoldilocksReduce> Goldilocks<T> {
    /// Wrap a backing value (a `u64` may be non-canonical in `[0, 2^64)`).
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Reduce into non-canonical 64-bit storage form `Goldilocks<u64>` (`[0, 2^64)`).
    #[inline]
    pub fn reduce_u64(self) -> Goldilocks<u64> {
        self.0.reduce_u64()
    }

    /// Fully reduce into canonical `[0, p)`.
    #[inline]
    pub fn reduce_fully(self) -> u64 {
        let x = self.reduce_u64().0;
        if x >= MODULUS {
            x - MODULUS
        } else {
            x
        }
    }

    /// Widening multiply into an unreduced `Goldilocks<u128>`, leaving room
    /// for up to two `u64` additions before a single reduction.
    #[inline]
    pub fn mul_wide<U: GoldilocksReduce>(self, rhs: Goldilocks<U>) -> Goldilocks<u128> {
        Goldilocks(widening_mul(self.reduce_u64().0, rhs.reduce_u64().0))
    }

    /// Widening square into an unreduced `Goldilocks<u128>`.
    #[inline]
    pub fn square_wide(self) -> Goldilocks<u128> {
        Goldilocks(widening_square(self.reduce_u64().0))
    }

    /// Exponentiation by square-and-multiply. Variable time in `n`.
    #[inline]
    pub fn pow(&self, n: u64) -> Goldilocks<u128> {
        Goldilocks(const_pow(self.reduce_u64().0, n))
    }

    /// `self^(2^n)` for `n >= 1`
    #[inline]
    fn sq_n(self, n: u32) -> Goldilocks<u128> {
        let mut y = self.square_wide();
        for _ in 1..n {
            y = y.square_wide();
        }
        y
    }

    #[inline]
    pub(crate) fn inv_impl(self) -> Option<Goldilocks<u128>> {
        let x = Goldilocks(self.reduce_fully());
        if x.0 == 0 {
            return None;
        }
        // Addition chain for `x^(p - 2)` where `p - 2 = 2^64 - 2^32 - 1`
        // (63 squarings + 9 multiplications).
        let t2 = x.sq_n(1) * x;
        let t3 = t2.sq_n(1) * x;
        let t6 = t3.sq_n(3) * t3;
        let t12 = t6.sq_n(6) * t6;
        let t24 = t12.sq_n(12) * t12;
        let t30 = t24.sq_n(6) * t6;
        let t31 = t30.sq_n(1) * x;
        let t63 = t31.sq_n(32) * t31;
        Some(t63.sq_n(1) * x)
    }
}

impl Goldilocks<u64> {
    /// Primitive `2^log_n`-th root of unity, for `log_n <= 32`.
    ///
    /// Squaring the root for `log_n` gives the root for `log_n - 1`.
    #[inline]
    pub const fn root_of_unity(log_n: u32) -> Self {
        assert!(log_n <= TWO_ADICITY, "no root of unity of this order");
        Self(reduce_u128_to_u64(const_pow(
            TWO_ADIC_ROOT.0,
            1 << (TWO_ADICITY - log_n),
        )))
    }
}

impl Goldilocks<u128> {
    /// `(self + rhs).reduce_u64()` for two products, without going through [`Acc`].
    #[inline]
    pub const fn reduce_sum(self, rhs: Self) -> Goldilocks<u64> {
        let (sum, carry) = self.0.overflowing_add(rhs.0);
        let hi = (sum >> 64) as u64;
        // Selecting the carry's value is faster than shifting it into place.
        let carry = if carry { 1 << 32 } else { 0 };
        Goldilocks(reduce_limbs(sum as u64, hi, (hi >> 32) | carry))
    }
}

impl Goldilocks<Acc> {
    pub const ZERO: Self = Self(Acc { lo: 0, hi: 0 });
}

// Comparison, hashing and formatting use the canonical value: `x` and `x + MODULUS`
// are the same element, so these can't be derived.

impl PartialEq for Goldilocks<u64> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.reduce_fully() == other.reduce_fully()
    }
}

impl Eq for Goldilocks<u64> {}

impl Hash for Goldilocks<u64> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.reduce_fully().hash(state);
    }
}

impl Debug for Goldilocks<u64> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.reduce_fully())
    }
}

/// Both operands are already reduced; the overflow correction keeps the sum in 64 bits.
impl Add for Goldilocks<u64> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (sum, over) = self.0.overflowing_add(rhs.0);
        let (mut sum, over) = sum.overflowing_add(if over { EPSILON } else { 0 });
        if over {
            sum = rare_add_epsilon(sum);
        }
        Self(sum)
    }
}

impl Sub for Goldilocks<u64> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (diff, under) = self.0.overflowing_sub(rhs.0);
        let (mut diff, under) = diff.overflowing_sub(if under { EPSILON } else { 0 });
        if under {
            diff = rare_sub_epsilon(diff);
        }
        Self(diff)
    }
}

impl Neg for Goldilocks<u64> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        // When canonical == 0 this returns MODULUS, which is valid non-canonical 0.
        Self(MODULUS - self.reduce_fully())
    }
}

impl<U: GoldilocksReduce, T: GoldilocksReduce> Mul<Goldilocks<U>> for Goldilocks<T> {
    type Output = Goldilocks<u128>;

    #[inline]
    fn mul(self, rhs: Goldilocks<U>) -> Goldilocks<u128> {
        self.mul_wide(rhs)
    }
}

impl Add<Goldilocks<u64>> for Goldilocks<u128> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Goldilocks<u64>) -> Self {
        Self(self.0 + u128::from(rhs.0))
    }
}

impl AddAssign<Goldilocks<u64>> for Goldilocks<u128> {
    #[inline]
    fn add_assign(&mut self, rhs: Goldilocks<u64>) {
        self.0 += u128::from(rhs.0);
    }
}

impl AddAssign<Goldilocks<u128>> for Goldilocks<Acc> {
    #[inline]
    #[allow(clippy::suspicious_op_assign_impl)]
    fn add_assign(&mut self, rhs: Goldilocks<u128>) {
        let (lo, carry) = self.0.lo.overflowing_add(rhs.0);
        self.0.lo = lo;
        self.0.hi += if HAS_CARRY_FLAG {
            u64::from(carry)
        } else {
            (rhs.0 >> 96) as u64
        };
    }
}

impl AddAssign for Goldilocks<Acc> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        let (lo, carry) = self.0.lo.overflowing_add(rhs.0.lo);
        self.0.lo = lo;
        self.0.hi += rhs.0.hi + u64::from(carry && HAS_CARRY_FLAG);
    }
}

impl Add<Goldilocks<u128>> for Goldilocks<Acc> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: Goldilocks<u128>) -> Self {
        self += rhs;
        self
    }
}

#[cfg(test)]
mod tests {
    use std::hash::{BuildHasher, RandomState};

    use ark_ff::{AdditiveGroup, FftField, Field, Fp64, MontBackend, MontConfig, PrimeField};
    use proptest::prelude::*;

    use super::*;

    #[derive(MontConfig)]
    #[modulus = "18446744069414584321"]
    #[generator = "7"]
    #[small_subgroup_base = "15"]
    #[small_subgroup_power = "1"]
    pub(super) struct ArkGoldilocksConfig;
    pub(super) type ArkField64 = Fp64<MontBackend<ArkGoldilocksConfig, 1>>;

    pub(super) fn to_ark(x: Field64) -> ArkField64 {
        ArkField64::from(x.0.reduce_fully())
    }

    // Include non-canonical inputs in `[MODULUS, u64::MAX]` to test lazy canonicalization!
    pub(super) const EDGES: [u64; 15] = [
        0,
        1,
        2,
        7,
        EPSILON - 1,
        EPSILON,
        EPSILON + 1,
        1 << 32,
        1 << 63,
        MODULUS - 2,
        MODULUS - 1,
        MODULUS,
        MODULUS + 1,
        u64::MAX - 1,
        u64::MAX,
    ];

    #[test]
    fn constants_and_edge_cases_match_arkworks() {
        assert_eq!(Field64::MODULUS, ArkField64::MODULUS);
        assert_eq!(
            Field64::GENERATOR.into_bigint(),
            ArkField64::GENERATOR.into_bigint()
        );
        assert_eq!(
            Field64::TWO_ADIC_ROOT_OF_UNITY.into_bigint(),
            ArkField64::TWO_ADIC_ROOT_OF_UNITY.into_bigint()
        );
        assert_eq!(
            Field64::LARGE_SUBGROUP_ROOT_OF_UNITY.map(PrimeField::into_bigint),
            ArkField64::LARGE_SUBGROUP_ROOT_OF_UNITY.map(PrimeField::into_bigint)
        );

        for &a_raw in &EDGES {
            let a = Field64::new(a_raw);
            let aa = ArkField64::from(a_raw % MODULUS);
            assert_eq!(to_ark(-a), -aa);
            assert_eq!(to_ark(a.double()), aa.double());
            assert_eq!(to_ark(a.square()), aa.square());
            assert_eq!(a.inverse().map(to_ark), aa.inverse());
            assert_eq!(widening_square_manual(a_raw), a.0.square_wide().0);

            for &b_raw in &EDGES {
                let b = Field64::new(b_raw);
                let ab = ArkField64::from(b_raw % MODULUS);
                assert_eq!(to_ark(a + b), aa + ab);
                assert_eq!(to_ark(a - b), aa - ab);
                assert_eq!(to_ark(a * b), aa * ab);
                assert_eq!(
                    to_ark(Field64((a.0.mul_wide(b.0) + b.0).reduce_u64())),
                    aa * ab + ab
                );
                assert_eq!(widening_mul_manual(a_raw, b_raw), a.0.mul_wide(b.0).0);
                assert_eq!(
                    to_ark(Field64::new(reduce_direct((a.0.mul_wide(b.0) + b.0).0))),
                    aa * ab + ab
                );
            }
        }
    }

    /// Reference multiplication: integer product, then `% MODULUS`.
    fn mul_mod(a: u64, b: u64) -> u64 {
        (u128::from(a) * u128::from(b) % u128::from(MODULUS)) as u64
    }

    #[test]
    fn pow_matches_repeated_multiplication() {
        for &a_raw in &EDGES {
            let a = Goldilocks::new(a_raw);
            let mut expected = 1;
            for n in 0..100 {
                assert_eq!(a.pow(n).reduce_fully(), expected, "{a_raw}^{n}");
                expected = mul_mod(expected, a_raw);
            }
            // Exponents too large to multiply out: `a^p = a` (Fermat).
            assert_eq!(a.pow(MODULUS).reduce_u64(), a);
        }
    }

    #[test]
    fn roots_of_unity_are_primitive() {
        // The order-2 root is `-1` and each root squares to the previous one, so the root
        // for `log_n` has order exactly `2^log_n`.
        let root = |log_n| Goldilocks::root_of_unity(log_n).reduce_fully();
        assert_eq!(root(0), 1);
        assert_eq!(root(1), MODULUS - 1);
        for log_n in 1..=TWO_ADICITY {
            assert_eq!(mul_mod(root(log_n), root(log_n)), root(log_n - 1));
        }
    }

    #[test]
    fn eq_hash_debug_use_canonical_value() {
        let state = RandomState::new();
        for (raw, canonical) in [(MODULUS, 0), (MODULUS + 1, 1), (u64::MAX, EPSILON - 1)] {
            let (a, b) = (Goldilocks::new(raw), Goldilocks::new(canonical));
            assert_eq!(a, b);
            assert_eq!(state.hash_one(a), state.hash_one(b));
            assert_eq!(format!("{a:?}"), canonical.to_string());
        }
        assert_ne!(Goldilocks::new(0), Goldilocks::new(1));
    }

    #[test]
    fn acc_reduces_longest_sums() {
        for x in [1, u128::from(MODULUS), 1 << 96, u128::MAX - 1, u128::MAX] {
            let x = Goldilocks::new(x);
            let mut power = Goldilocks::<Acc>::ZERO + x;
            let mut sum = Goldilocks::<Acc>::ZERO;
            for _ in 1..32 {
                power += power;
                sum += power;
            }
            // `2 + 4 + … + 2^31` terms.
            let expected = (x.reduce_u64() * Goldilocks::new(EPSILON - 1)).reduce_u64();
            assert_eq!(sum.reduce_u64(), expected);
        }
    }

    proptest! {
        #[test]
        fn proptest_ops_including_non_canonical(
            a_raw in any::<u64>(),
            b_raw in any::<u64>(),
            c_raw in any::<u64>(),
            d_raw in any::<u64>(),
        ) {
            let (a, b, c, d) = (
                Field64::new(a_raw),
                Field64::new(b_raw),
                Field64::new(c_raw),
                Field64::new(d_raw),
            );
            let (aa, ab, ac, ad) = (
                ArkField64::from(a_raw % MODULUS),
                ArkField64::from(b_raw % MODULUS),
                ArkField64::from(c_raw % MODULUS),
                ArkField64::from(d_raw % MODULUS),
            );

            prop_assert_eq!(to_ark(a + b), aa + ab);
            prop_assert_eq!(to_ark(a - b), aa - ab);
            prop_assert_eq!(to_ark(a * b), aa * ab);
            prop_assert_eq!(to_ark(-a), -aa);
            prop_assert_eq!(to_ark(a.square()), aa.square());
            prop_assert_eq!(a.inverse().map(to_ark), aa.inverse());
            prop_assert_eq!(to_ark(Field64((a.0.mul_wide(b.0) + c.0).reduce_u64())), aa * ab + ac);

            let sop = Field64::sum_of_products(&[a, b, c, d], &[d, c, b, a]);
            let ark_sop = ArkField64::sum_of_products(&[aa, ab, ac, ad], &[ad, ac, ab, aa]);
            prop_assert_eq!(to_ark(sop), ark_sop);

            prop_assert_eq!(widening_mul_manual(a_raw, b_raw), a.0.mul_wide(b.0).0);
            prop_assert_eq!(widening_square_manual(a_raw), a.0.square_wide().0);
            prop_assert_eq!(
                to_ark(Field64::new(reduce_direct((a.0.mul_wide(b.0) + c.0).0))),
                aa * ab + ac
            );
        }

        #[test]
        fn proptest_acc(pairs in prop::collection::vec((any::<u64>(), any::<u64>()), 0..64)) {
            let mut acc = Goldilocks::<Acc>::ZERO;
            let mut expected = ArkField64::ZERO;
            for (x_raw, y_raw) in pairs {
                let x = Goldilocks::new(x_raw);
                let y = Goldilocks::new(y_raw);
                acc += x.mul_wide(y);
                expected += ArkField64::from(x_raw % MODULUS) * ArkField64::from(y_raw % MODULUS);
            }
            prop_assert_eq!(to_ark(Field64(acc.reduce_u64())), expected);
        }
    }
}

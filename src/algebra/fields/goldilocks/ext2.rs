//! Degree-2 extension field `Field64_2 = F_p[u] / (u^2 - 7)` over Goldilocks (`p = 2^64 - 2^32 + 1`).
//!
//! Stores `(c0, c1)` as non-canonical `Goldilocks<u64>` coordinates in `[0, 2^64)` and uses:
//! - Branchless shift-sub `mul_by_7` (no `u128` multiply, no borrow path, no second carry)
//! - Delayed 128-bit reduction via `2^128 ≡ p - 2^32 (mod p)` (2 `reduce128` per mul/square)
//! - Delayed-reduction norm for `inverse` (1 `reduce128` for `c0^2 - 7*c1^2`)
//! - Multiplication-free Frobenius map (`7^((p-1)/2) = -1`)
//! - Karatsuba 3-accumulator `Acc2` for `sum_of_products` / dot products (3 widening muls per term,
//!   only 3 `reduce128` for up to `2^31` terms)

use core::ops::AddAssign;

use super::{
    cold_path, reduce128, widening_mul, widening_square, Acc, Field64, Goldilocks,
    GoldilocksReduce, EPSILON, MODULUS,
};

/// `2^128 mod p = p - 2^32 = 0xffff_fffe_0000_0001` (since `2^96 ≡ -1 (mod p)`).
const TWO_128_MOD_P: u128 = (MODULUS - (1u64 << 32)) as u128;

/// Quadratic non-residue `W = 7` defining `F_{p^2} = F_p[u] / (u^2 - 7)`.
pub const NONRESIDUE: Field64 = Goldilocks::new(7);

/// Degree-2 extension of Goldilocks: `c0 + c1 * u` where `u^2 = 7`.
#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct Goldilocks2 {
    pub c0: Field64,
    pub c1: Field64,
}

pub type Field64_2 = Goldilocks2;

/// Delayed-reduction Karatsuba accumulator for sums of up to `2^31` `Goldilocks2` products.
///
/// Accumulates `Σ a0*b0`, `Σ a1*b1`, and `Σ (a0 + a1)*(b0 + b1)` using 3 base [`Acc`]s
/// (3 widening muls per term instead of 4) and finishes with 3 [`reduce128`] calls.
#[derive(Copy, Clone, Default)]
pub struct Acc2 {
    acc00: Goldilocks<Acc>,
    acc11: Goldilocks<Acc>,
    acc_sum: Goldilocks<Acc>,
}

impl Acc2 {
    pub const ZERO: Self = Self {
        acc00: Goldilocks::<Acc>::ZERO,
        acc11: Goldilocks::<Acc>::ZERO,
        acc_sum: Goldilocks::<Acc>::ZERO,
    };

    #[inline]
    pub fn add_product(&mut self, a: Goldilocks2, b: Goldilocks2) {
        self.acc00 += a.c0.mul_wide(b.c0);
        self.acc11 += a.c1.mul_wide(b.c1);
        let sa = a.c0.add_impl(a.c1);
        let sb = b.c0.add_impl(b.c1);
        self.acc_sum += sa.mul_wide(sb);
    }

    #[inline]
    pub fn reduce(self) -> Goldilocks2 {
        let v0 = self.acc00.reduce_u64();
        let v1 = self.acc11.reduce_u64();
        let v2 = self.acc_sum.reduce_u64();
        let c0 = v0.add_impl(mul_by_7(v1));
        let c1 = v2.sub_impl(v0).sub_impl(v1);
        Goldilocks2 { c0, c1 }
    }
}

impl AddAssign<(Goldilocks2, Goldilocks2)> for Acc2 {
    #[inline]
    fn add_assign(&mut self, (a, b): (Goldilocks2, Goldilocks2)) {
        self.add_product(a, b);
    }
}

/// Reduce the sum of any two `u128` values modulo `p` directly in 64-bit limbs,
/// completely branchless and without any 128-bit carry chain.
///
/// Splits `p0 + p1 = lo + m_lo * 2^64 + h * 2^96` where `m_lo < 2^32` and `h < 2^33`,
/// then folds `2^96 ≡ -1` and `2^64 ≡ 2^32 - 1 (mod p)`.
#[inline]
const fn reduce_sum2(p0: u128, p1: u128) -> Field64 {
    let l0 = p0 as u64;
    let h0 = (p0 >> 64) as u64;
    let l1 = p1 as u64;
    let h1 = (p1 >> 64) as u64;

    let (lo, c0) = l0.overflowing_add(l1);
    let m = (h0 & 0xffff_ffff) + (h1 & 0xffff_ffff) + (c0 as u64);
    let m_lo = m & 0xffff_ffff;
    let h = (h0 >> 32) + (h1 >> 32) + (m >> 32);

    let (t0, borrow) = lo.overflowing_sub(h);
    let t0 = if borrow { t0 - EPSILON } else { t0 };
    let t1 = (m_lo << 32) - m_lo;
    let (res, carry) = t0.overflowing_add(t1);
    Goldilocks(if carry { res + EPSILON } else { res })
}

/// Fast branchless multiplication by `NONRESIDUE = 7` modulo `p` into `[0, 2^64)`.
///
/// Uses `(x as u128) * 7` on 64-bit targets (emits parallel `lsl+sub` and `umulh`) and
/// shift-sub on `wasm32` (avoids `__multi3`). Since `hi ∈ [0, 6]`, there is no borrow
/// and at most one carry (`res < 6 * 2^32`, so `res + EPSILON < p`).
#[inline]
pub const fn mul_by_7(x: Field64) -> Field64 {
    #[cfg(target_arch = "wasm32")]
    let (lo, hi) = {
        let v = x.0;
        let (lo, borrow) = (v << 3).overflowing_sub(v);
        let hi = (v >> 61) - (borrow as u64);
        (lo, hi)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (lo, hi) = {
        let prod = (x.0 as u128) * 7;
        (prod as u64, (prod >> 64) as u64)
    };
    let t = (hi << 32) - hi;
    let (res, carry) = lo.overflowing_add(t);
    Goldilocks(if carry { res + EPSILON } else { res })
}

/// Subtract two `u128` values modulo `p`, returning an exact congruent `u128`.
///
/// On borrow, folds `-2^128 ≡ +2^32 (mod p)`; if adding `2^32` wraps (only when `0 < b - a <= 2^32`),
/// folds `2^128 ≡ p - 2^32 (mod p)`.
#[inline]
const fn sub_u128_mod(a: u128, b: u128) -> u128 {
    let (diff, borrow) = a.overflowing_sub(b);
    if borrow {
        let (adj, carry) = diff.overflowing_add(1u128 << 32);
        if carry {
            cold_path();
            adj + TWO_128_MOD_P
        } else {
            adj
        }
    } else {
        diff
    }
}

impl Goldilocks2 {
    #[inline]
    pub const fn new(c0: Field64, c1: Field64) -> Self {
        Self { c0, c1 }
    }

    #[inline]
    pub(crate) const fn add_impl(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.add_impl(rhs.c0),
            c1: self.c1.add_impl(rhs.c1),
        }
    }

    #[inline]
    pub(crate) const fn sub_impl(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.sub_impl(rhs.c0),
            c1: self.c1.sub_impl(rhs.c1),
        }
    }

    #[inline]
    pub(crate) const fn neg_impl(self) -> Self {
        Self {
            c0: self.c0.neg_impl(),
            c1: self.c1.neg_impl(),
        }
    }

    #[inline]
    pub(crate) const fn double_impl(self) -> Self {
        Self {
            c0: self.c0.add_impl(self.c0),
            c1: self.c1.add_impl(self.c1),
        }
    }

    /// Multiply by a base-field scalar: `(c0 * s, c1 * s)`.
    #[inline]
    pub(crate) const fn mul_by_base_impl(self, s: Field64) -> Self {
        Self {
            c0: self.c0.mul_impl(s),
            c1: self.c1.mul_impl(s),
        }
    }

    /// Delayed-reduction schoolbook multiplication:
    /// 4 widening muls + branchless `mul_by_7` + 2 branchless 64-bit limb `reduce_sum2`.
    #[inline]
    pub(crate) const fn mul_impl(self, rhs: Self) -> Self {
        let a1_7 = mul_by_7(self.c1);
        let c0 = reduce_sum2(
            widening_mul(self.c0.0, rhs.c0.0),
            widening_mul(a1_7.0, rhs.c1.0),
        );
        let c1 = reduce_sum2(
            widening_mul(self.c0.0, rhs.c1.0),
            widening_mul(self.c1.0, rhs.c0.0),
        );
        Self { c0, c1 }
    }

    /// Low-latency delayed-reduction squaring:
    /// `(a0^2 + (7*a1)*a1, (2*a0)*a1)` — 3 widening muls + 2 independent reductions.
    #[inline]
    pub(crate) const fn square_impl(self) -> Self {
        let a0_sq = widening_square(self.c0.0);
        let a1_7 = mul_by_7(self.c1);
        let a1_sq_7 = widening_mul(a1_7.0, self.c1.0);
        let a0_2 = self.c0.add_impl(self.c0);
        let c0 = reduce_sum2(a0_sq, a1_sq_7);
        let c1 = Goldilocks(reduce128(widening_mul(a0_2.0, self.c1.0)));
        Self { c0, c1 }
    }

    /// Norm `N(a) = a0^2 - 7 * a1^2 ∈ F_p` with delayed 128-bit reduction (1 `reduce128`).
    #[inline]
    pub(crate) const fn norm_impl(self) -> Field64 {
        let a0_sq = widening_square(self.c0.0);
        let a1_sq_7 = widening_mul(mul_by_7(self.c1).0, self.c1.0);
        Goldilocks(reduce128(sub_u128_mod(a0_sq, a1_sq_7)))
    }

    /// Inverse `(a0 - a1*u) / (a0^2 - 7*a1^2)` using delayed-reduction norm + 1 base inverse.
    #[inline]
    pub(crate) const fn inv_impl(self) -> Option<Self> {
        let norm = self.norm_impl();
        let Some(norm_inv) = norm.inv_impl() else {
            return None;
        };
        Some(Self {
            c0: self.c0.mul_impl(norm_inv),
            c1: self.c1.mul_impl(norm_inv).neg_impl(),
        })
    }

    /// Frobenius automorphism `(c0 + c1*u)^(p^power) = c0 + (-1)^power * c1 * u`.
    #[inline]
    pub(crate) const fn frobenius_impl(self, power: usize) -> Self {
        if power & 1 == 1 {
            Self {
                c0: self.c0,
                c1: self.c1.neg_impl(),
            }
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn sum_of_products_impl<const T: usize>(a: &[Self; T], b: &[Self; T]) -> Self {
        match T {
            0 => Self::new(Goldilocks(0), Goldilocks(0)),
            1 => a[0].mul_impl(b[0]),
            _ => {
                let mut acc = Acc2::ZERO;
                for i in 0..T {
                    acc.add_product(a[i], b[i]);
                }
                acc.reduce()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ark_ff::{AdditiveGroup, Field, Fp2, Fp2Config, Fp64, MontBackend, MontConfig, MontFp};
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
    use proptest::prelude::*;
    use spongefish::{Decoding, Encoding, NargDeserialize};

    use super::*;

    #[derive(MontConfig)]
    #[modulus = "18446744069414584321"]
    #[generator = "7"]
    #[small_subgroup_base = "15"]
    #[small_subgroup_power = "1"]
    struct RefConfig;
    type RefFp = Fp64<MontBackend<RefConfig, 1>>;

    struct RefFp2Config;
    impl Fp2Config for RefFp2Config {
        type Fp = RefFp;

        const NONRESIDUE: Self::Fp = MontFp!("7");

        const FROBENIUS_COEFF_FP2_C1: &'static [Self::Fp] =
            &[MontFp!("1"), MontFp!("18446744069414584320")];
    }
    type RefFp2 = Fp2<RefFp2Config>;

    fn to_ref_fp(x: Field64) -> RefFp {
        RefFp::from(x.reduce_fully())
    }

    fn to_ref(x: Field64_2) -> RefFp2 {
        RefFp2::new(to_ref_fp(x.c0), to_ref_fp(x.c1))
    }

    fn assert_eq_ref(actual: Field64_2, expected: RefFp2) {
        assert_eq!(to_ref(actual), expected);
    }

    fn arb_elem() -> impl Strategy<Value = Field64_2> {
        let limb = prop_oneof![
            1 => Just(0u64),
            1 => Just(1u64),
            1 => Just(MODULUS - 1),
            1 => Just(MODULUS),
            1 => Just(MODULUS + 1),
            1 => Just(u64::MAX),
            6 => any::<u64>(),
        ];
        (limb.clone(), limb).prop_map(|(c0, c1)| Field64_2::new(Goldilocks(c0), Goldilocks(c1)))
    }

    #[test]
    fn edge_cases_non_canonical() {
        let extremes = [0u64, 1, 2, MODULUS - 1, MODULUS, MODULUS + 1, u64::MAX];
        for &a0 in &extremes {
            for &a1 in &extremes {
                let a = Field64_2::new(Goldilocks(a0), Goldilocks(a1));
                let ra = to_ref(a);
                assert_eq_ref(a.square(), ra.square());
                assert_eq_ref(-a, -ra);
                assert_eq_ref(a.double(), ra.double());
                assert_eq!(a.inverse().map(to_ref), ra.inverse());
                assert_eq!(a.legendre(), ra.legendre());
                if let Some(s) = a.sqrt() {
                    assert_eq!(s.square(), a);
                } else {
                    assert!(ra.sqrt().is_none());
                }
            }
        }
    }

    proptest! {
        #[test]
        fn mul_by_7_matches_ref(x in any::<u64>()) {
            let g = Goldilocks(x);
            assert_eq!(to_ref_fp(mul_by_7(g)), to_ref_fp(g) * RefFp::from(7u64));
        }

        #[test]
        fn arithmetic_matches_ref(a in arb_elem(), b in arb_elem(), s in any::<u64>()) {
            let ra = to_ref(a);
            let rb = to_ref(b);
            let gs = Goldilocks(s);
            let rs = to_ref_fp(gs);

            assert_eq_ref(a + b, ra + rb);
            assert_eq_ref(a - b, ra - rb);
            assert_eq_ref(-a, -ra);
            assert_eq_ref(a.double(), ra.double());
            assert_eq_ref(a * b, ra * rb);
            assert_eq_ref(a.square(), ra.square());
            assert_eq_ref(a.mul_by_base_prime_field(&gs), ra.mul_by_base_prime_field(&rs));
            assert_eq!(a.inverse().map(to_ref), ra.inverse());
            assert_eq!(a == b, ra == rb);
            assert_eq!(a.cmp(&b), ra.cmp(&rb));

            for power in 0..4usize {
                let mut af = a;
                let mut rf = ra;
                af.frobenius_map_in_place(power);
                rf.frobenius_map_in_place(power);
                assert_eq_ref(af, rf);
            }
        }

        #[test]
        fn sqrt_and_legendre_match_ref(a in arb_elem()) {
            let ra = to_ref(a);
            assert_eq!(a.legendre(), ra.legendre());
            match (a.sqrt(), ra.sqrt()) {
                (Some(s), Some(_)) => assert_eq!(s.square(), a),
                (None, None) => {}
                (l, r) => panic!("sqrt mismatch: custom={l:?} ref={r:?}"),
            }
        }

        #[test]
        fn sum_of_products_and_acc2_match_ref(
            a in prop::collection::vec(arb_elem(), 1..64),
            b in prop::collection::vec(arb_elem(), 1..64),
        ) {
            let n = a.len().min(b.len());
            let mut acc = Acc2::ZERO;
            let mut expected = RefFp2::ZERO;
            for i in 0..n {
                acc += (a[i], b[i]);
                expected += to_ref(a[i]) * to_ref(b[i]);
            }
            assert_eq_ref(acc.reduce(), expected);

            if n >= 8 {
                let a8: [Field64_2; 8] = a[..8].try_into().unwrap();
                let b8: [Field64_2; 8] = b[..8].try_into().unwrap();
                let sop = Field64_2::sum_of_products(&a8, &b8);
                let ref_sop: RefFp2 = (0..8).map(|i| to_ref(a8[i]) * to_ref(b8[i])).sum();
                assert_eq_ref(sop, ref_sop);
            }
        }

        #[test]
        fn serialization_and_spongefish_match_ref(a in arb_elem(), raw in prop::array::uniform32(any::<u8>())) {
            let ra = to_ref(a);

            // ark_serialize roundtrip + byte equality with Arkworks Fp2
            let mut c_bytes = Vec::new();
            let mut r_bytes = Vec::new();
            a.serialize_compressed(&mut c_bytes).unwrap();
            ra.serialize_compressed(&mut r_bytes).unwrap();
            assert_eq!(c_bytes, r_bytes);
            let dec = Field64_2::deserialize_compressed(c_bytes.as_slice()).unwrap();
            assert_eq!(dec, a);

            // spongefish Encoding + NargDeserialize byte equality with Arkworks Fp2
            let enc = a.encode();
            let ref_enc = ra.encode();
            assert_eq!(enc.as_ref(), ref_enc.as_ref());
            let mut slice = enc.as_ref();
            let narg_dec = Field64_2::deserialize_from_narg(&mut slice).unwrap();
            assert_eq!(narg_dec, a);
            assert!(slice.is_empty());

            // spongefish Decoding byte equality with Arkworks Fp2
            let mut c_buf = <Field64_2 as Decoding<[u8]>>::Repr::default();
            let mut r_buf = <RefFp2 as Decoding<[u8]>>::Repr::default();
            assert_eq!(c_buf.as_mut().len(), r_buf.as_mut().len());
            for (i, b) in c_buf.as_mut().iter_mut().enumerate() {
                *b = raw[i % 32].wrapping_add(i as u8);
            }
            r_buf.as_mut().copy_from_slice(c_buf.as_mut());
            let decoded = Field64_2::decode(c_buf);
            let ref_decoded = RefFp2::decode(r_buf);
            assert_eq_ref(decoded, ref_decoded);
        }
    }
}

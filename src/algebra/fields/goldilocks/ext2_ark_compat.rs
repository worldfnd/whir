//! Arkworks (`ark_ff`), `ark_serialize`, and `spongefish` compatibility boilerplate
//! for [`Goldilocks2`] (`Field64_2`).
//!
//! All arithmetic delegates to the core methods in [`super::ext2`], and boundaries
//! requiring unique representation lazily canonicalize each coordinate via
//! [`GoldilocksReduce::reduce_fully`].

use core::{
    cmp::Ordering,
    fmt::{self, Debug, Display, Formatter},
    hash::{Hash, Hasher},
    iter::{Product, Sum},
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use ark_ff::{
    AdditiveGroup, FftField, Field, LegendreSymbol, One, PrimeField, SqrtPrecomputation, Zero,
};
use ark_serialize::{
    CanonicalDeserialize, CanonicalDeserializeWithFlags, CanonicalSerialize,
    CanonicalSerializeWithFlags, Compress, EmptyFlags, Flags, SerializationError, Valid, Validate,
};
use ark_std::{
    io::{Read, Write},
    rand::{
        distributions::{Distribution, Standard},
        Rng,
    },
};
use zeroize::Zeroize;

use super::{
    ext2::{Goldilocks2, NONRESIDUE},
    Field64, Goldilocks, GoldilocksReduce, MODULUS,
};

// ── Comparison, formatting, hashing, zeroize (lazy canonicalization) ────────

impl PartialEq for Goldilocks2 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.c0 == other.c0 && self.c1 == other.c1
    }
}

impl Eq for Goldilocks2 {}

impl Hash for Goldilocks2 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.c0.hash(state);
        self.c1.hash(state);
    }
}

impl Ord for Goldilocks2 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.c1.cmp(&other.c1).then_with(|| self.c0.cmp(&other.c0))
    }
}

impl PartialOrd for Goldilocks2 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Debug for Goldilocks2 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Goldilocks2({}, {})", self.c0, self.c1)
    }
}

impl Display for Goldilocks2 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Goldilocks2({} + {} * u)", self.c0, self.c1)
    }
}

impl Zeroize for Goldilocks2 {
    fn zeroize(&mut self) {
        self.c0.zeroize();
        self.c1.zeroize();
    }
}

// ── Operators (all val/ref combinations required by ark_ff::Field) ──────────

impl Neg for Goldilocks2 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.neg_impl()
    }
}

macro_rules! impl_ext2_op_variants {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident, $body:expr) => {
        impl $trait<Self> for Goldilocks2 {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: Self) -> Self {
                let f: fn(Self, Self) -> Self = $body;
                f(self, rhs)
            }
        }

        impl $trait<&Self> for Goldilocks2 {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &Self) -> Self {
                self.$method(*rhs)
            }
        }

        impl $trait<&mut Self> for Goldilocks2 {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &mut Self) -> Self {
                self.$method(*rhs)
            }
        }

        impl $trait<Goldilocks2> for &Goldilocks2 {
            type Output = Goldilocks2;

            #[inline]
            fn $method(self, rhs: Goldilocks2) -> Goldilocks2 {
                (*self).$method(rhs)
            }
        }

        impl $trait<&Goldilocks2> for &Goldilocks2 {
            type Output = Goldilocks2;

            #[inline]
            fn $method(self, rhs: &Goldilocks2) -> Goldilocks2 {
                (*self).$method(*rhs)
            }
        }

        impl $assign_trait<Self> for Goldilocks2 {
            #[inline]
            fn $assign_method(&mut self, rhs: Self) {
                *self = (*self).$method(rhs);
            }
        }

        impl $assign_trait<&Self> for Goldilocks2 {
            #[inline]
            fn $assign_method(&mut self, rhs: &Self) {
                *self = (*self).$method(*rhs);
            }
        }

        impl $assign_trait<&mut Self> for Goldilocks2 {
            #[inline]
            fn $assign_method(&mut self, rhs: &mut Self) {
                *self = (*self).$method(*rhs);
            }
        }
    };
}

impl_ext2_op_variants!(Add, add, AddAssign, add_assign, Goldilocks2::add_impl);
impl_ext2_op_variants!(Sub, sub, SubAssign, sub_assign, Goldilocks2::sub_impl);
impl_ext2_op_variants!(Mul, mul, MulAssign, mul_assign, Goldilocks2::mul_impl);
impl_ext2_op_variants!(Div, div, DivAssign, div_assign, |a, b| {
    a.mul_impl(b.inv_impl().expect("division by zero"))
});

impl Sum for Goldilocks2 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

impl<'a> Sum<&'a Self> for Goldilocks2 {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}

impl Product for Goldilocks2 {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, Mul::mul)
    }
}

impl<'a> Product<&'a Self> for Goldilocks2 {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().product()
    }
}

// ── Integer & base-field conversions ────────────────────────────────────────

impl From<Field64> for Goldilocks2 {
    #[inline]
    fn from(v: Field64) -> Self {
        Self::new(v, Goldilocks(0))
    }
}

macro_rules! impl_ext2_from_int {
    ($($t:ty),*) => {
        $(
            impl From<$t> for Goldilocks2 {
                #[inline]
                fn from(v: $t) -> Self {
                    Self::new(Field64::from(v), Goldilocks(0))
                }
            }
        )*
    };
}

impl_ext2_from_int!(bool, u8, u16, u32, u64, u128, i8, i16, i32, i64, i128);

// ── ark_ff::Field & FftField ────────────────────────────────────────────────

impl Zero for Goldilocks2 {
    #[inline]
    fn zero() -> Self {
        Self::new(Goldilocks(0), Goldilocks(0))
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }
}

impl One for Goldilocks2 {
    #[inline]
    fn one() -> Self {
        Self::ONE
    }

    #[inline]
    fn is_one(&self) -> bool {
        self.c0.is_one() && self.c1.is_zero()
    }
}

impl AdditiveGroup for Goldilocks2 {
    type Scalar = Self;

    const ZERO: Self = Self::new(Goldilocks(0), Goldilocks(0));

    #[inline]
    fn double_in_place(&mut self) -> &mut Self {
        *self = self.double_impl();
        self
    }

    #[inline]
    fn neg_in_place(&mut self) -> &mut Self {
        *self = self.neg_impl();
        self
    }
}

/// `(p + 1) / 2` = `1 / 2 (mod p)`.
const TWO_INV: Field64 = Goldilocks((MODULUS >> 1) + 1);

impl Field for Goldilocks2 {
    type BasePrimeField = Field64;

    const ONE: Self = Self::new(Goldilocks(1), Goldilocks(0));
    const NEG_ONE: Self = Self::new(Goldilocks(MODULUS - 1), Goldilocks(0));
    const SQRT_PRECOMP: Option<SqrtPrecomputation<Self>> = None;

    fn extension_degree() -> u64 {
        2
    }

    #[inline]
    fn from_base_prime_field(elem: Self::BasePrimeField) -> Self {
        Self::new(elem, Goldilocks(0))
    }

    #[inline]
    fn to_base_prime_field_elements(&self) -> impl Iterator<Item = Self::BasePrimeField> {
        [self.c0, self.c1].into_iter()
    }

    fn from_base_prime_field_elems(
        elems: impl IntoIterator<Item = Self::BasePrimeField>,
    ) -> Option<Self> {
        let mut iter = elems.into_iter();
        let c0 = iter.next()?;
        let c1 = iter.next()?;
        iter.next().is_none().then_some(Self::new(c0, c1))
    }

    #[inline]
    fn characteristic() -> &'static [u64] {
        &[MODULUS]
    }

    #[inline]
    fn from_random_bytes_with_flags<F: Flags>(bytes: &[u8]) -> Option<(Self, F)> {
        let split_at = bytes.len() / 2;
        let c0 = Field64::from_random_bytes(&bytes[..split_at])?;
        let (c1, flags) = Field64::from_random_bytes_with_flags(&bytes[split_at..])?;
        Some((Self::new(c0, c1), flags))
    }

    #[inline]
    fn sum_of_products<const T: usize>(a: &[Self; T], b: &[Self; T]) -> Self {
        Self::sum_of_products_impl(a, b)
    }

    #[inline]
    fn square(&self) -> Self {
        self.square_impl()
    }

    #[inline]
    fn square_in_place(&mut self) -> &mut Self {
        *self = self.square_impl();
        self
    }

    #[inline]
    fn inverse(&self) -> Option<Self> {
        self.inv_impl()
    }

    #[inline]
    fn inverse_in_place(&mut self) -> Option<&mut Self> {
        self.inv_impl().map(|inv| {
            *self = inv;
            self
        })
    }

    #[inline]
    fn frobenius_map_in_place(&mut self, power: usize) {
        *self = self.frobenius_impl(power);
    }

    #[inline]
    fn legendre(&self) -> LegendreSymbol {
        self.norm_impl().legendre()
    }

    fn sqrt(&self) -> Option<Self> {
        // Complex method for quadratic extensions (matching ark_ff::QuadExtField::sqrt).
        if self.c1.is_zero() {
            if self.c0.legendre().is_qr() {
                return self.c0.sqrt().map(|c0| Self::new(c0, Goldilocks(0)));
            }
            return (self.c0 / NONRESIDUE)
                .sqrt()
                .map(|c1| Self::new(Goldilocks(0), c1));
        }

        let alpha = self.norm_impl().sqrt()?;
        let mut delta = (alpha + self.c0) * TWO_INV;
        if delta.legendre().is_qnr() {
            delta -= alpha;
        }
        let c0 = delta.sqrt()?;
        let c0_inv = c0.inverse()?;
        let cand = Self::new(c0, self.c1 * TWO_INV * c0_inv);
        (cand.square() == *self).then_some(cand)
    }

    fn sqrt_in_place(&mut self) -> Option<&mut Self> {
        self.sqrt().map(|s| {
            *self = s;
            self
        })
    }

    #[inline]
    fn mul_by_base_prime_field(&self, elem: &Self::BasePrimeField) -> Self {
        self.mul_by_base_impl(*elem)
    }
}

impl FftField for Goldilocks2 {
    const GENERATOR: Self = Self::new(Field64::GENERATOR, Goldilocks(0));
    const TWO_ADICITY: u32 = Field64::TWO_ADICITY;
    const TWO_ADIC_ROOT_OF_UNITY: Self = Self::new(Field64::TWO_ADIC_ROOT_OF_UNITY, Goldilocks(0));
    const SMALL_SUBGROUP_BASE: Option<u32> = Field64::SMALL_SUBGROUP_BASE;
    const SMALL_SUBGROUP_BASE_ADICITY: Option<u32> = Field64::SMALL_SUBGROUP_BASE_ADICITY;
    const LARGE_SUBGROUP_ROOT_OF_UNITY: Option<Self> =
        if let Some(x) = Field64::LARGE_SUBGROUP_ROOT_OF_UNITY {
            Some(Self::new(x, Goldilocks(0)))
        } else {
            None
        };
}

impl Distribution<Goldilocks2> for Standard {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Goldilocks2 {
        Goldilocks2::new(rng.gen(), rng.gen())
    }
}

// ── ark_serialize boilerplate ───────────────────────────────────────────────

impl Valid for Goldilocks2 {
    const TRIVIAL_CHECK: bool = true;

    #[inline]
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}

impl CanonicalSerializeWithFlags for Goldilocks2 {
    #[inline]
    fn serialize_with_flags<W: Write, F: Flags>(
        &self,
        mut writer: W,
        flags: F,
    ) -> Result<(), SerializationError> {
        self.c0.serialize_compressed(&mut writer)?;
        self.c1.serialize_with_flags(&mut writer, flags)?;
        Ok(())
    }

    #[inline]
    fn serialized_size_with_flags<F: Flags>(&self) -> usize {
        self.c0.compressed_size() + self.c1.serialized_size_with_flags::<F>()
    }
}

impl CanonicalSerialize for Goldilocks2 {
    #[inline]
    fn serialize_with_mode<W: Write>(
        &self,
        writer: W,
        _compress: Compress,
    ) -> Result<(), SerializationError> {
        self.serialize_with_flags(writer, EmptyFlags)
    }

    #[inline]
    fn serialized_size(&self, _compress: Compress) -> usize {
        16
    }
}

impl CanonicalDeserializeWithFlags for Goldilocks2 {
    #[inline]
    fn deserialize_with_flags<R: Read, F: Flags>(
        mut reader: R,
    ) -> Result<(Self, F), SerializationError> {
        let c0 = Field64::deserialize_compressed(&mut reader)?;
        let (c1, flags) = Field64::deserialize_with_flags(&mut reader)?;
        Ok((Self::new(c0, c1), flags))
    }
}

impl CanonicalDeserialize for Goldilocks2 {
    #[inline]
    fn deserialize_with_mode<R: Read>(
        reader: R,
        _compress: Compress,
        _validate: Validate,
    ) -> Result<Self, SerializationError> {
        Self::deserialize_with_flags::<R, EmptyFlags>(reader).map(|(elem, _)| elem)
    }
}

// ── spongefish transcript boilerplate ───────────────────────────────────────

impl spongefish::Unit for Goldilocks2 {
    const ZERO: Self = Self::new(Goldilocks(0), Goldilocks(0));
}

impl spongefish::Encoding<[u8]> for Goldilocks2 {
    #[inline]
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.c0.reduce_fully().to_le_bytes());
        out[8..].copy_from_slice(&self.c1.reduce_fully().to_le_bytes());
        out
    }
}

/// Stack-allocated 80-byte decoding buffer (`2 * (8 + 32)` bytes, matching `spongefish::ark_ff`).
pub struct Goldilocks2DecodingBuf([u8; 80]);

impl Default for Goldilocks2DecodingBuf {
    #[inline]
    fn default() -> Self {
        Self([0u8; 80])
    }
}

impl AsMut<[u8]> for Goldilocks2DecodingBuf {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl spongefish::Decoding<[u8]> for Goldilocks2 {
    type Repr = Goldilocks2DecodingBuf;

    #[inline]
    fn decode(repr: Self::Repr) -> Self {
        let c0 = Field64::from_le_bytes_mod_order(&repr.0[..40]);
        let c1 = Field64::from_le_bytes_mod_order(&repr.0[40..]);
        Self::new(c0, c1)
    }
}

impl spongefish::NargDeserialize for Goldilocks2 {
    fn deserialize_from_narg(buf: &mut &[u8]) -> spongefish::VerificationResult<Self> {
        if buf.len() < 16 {
            return Err(spongefish::VerificationError);
        }
        let (head, tail) = buf.split_at(16);
        *buf = tail;
        let c0 = Field64::from_le_bytes_mod_order(&head[..8]);
        let c1 = Field64::from_le_bytes_mod_order(&head[8..]);
        Ok(Self::new(c0, c1))
    }
}

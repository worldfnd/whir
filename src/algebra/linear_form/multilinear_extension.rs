//! `MultilinearExtension`: the linear form that evaluates a vector's multilinear extension at a point.

use ark_ff::Field;

use super::{encode_tag, encode_vector, Evaluate, LinearForm};
use crate::{
    algebra::{embedding::Embedding, eval_eq, mixed_multilinear_extend},
    transcript::Encoding,
    utils::zip_strict,
};

/// Multilinear extension evaluation as a linear form $𝔽^n → 𝔽$.
///
/// Given a multilinear function $f ∈ 𝔽^(≤ 1)[X_0,…,X_(k-1)]$ represented by a vector $v ∈ 𝔽^n$ with
/// $n = 2^k$ using the boolean hypercube evaluation basis such that $v_i = f( bits(i) )$ where
/// $bits: ℕ → {0,1}^k$ lists bits from most to least significant. This linear form
/// evaluates to $f(x)$ for some fixed point $x ∈ 𝔽^k$.
///
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct MultilinearExtension<F: Field> {
    pub point: Vec<F>,
}

impl<F: Field> MultilinearExtension<F> {
    pub const fn new(point: Vec<F>) -> Self {
        Self { point }
    }
}

impl<F: Field + Encoding> Encoding for MultilinearExtension<F> {
    type Encoded = Vec<u8>;

    fn encode(&self) -> Self::Encoded {
        let mut out = Vec::new();
        encode_tag(&mut out, "whir/multilinear-extension");
        encode_vector(&mut out, &self.point);
        out
    }
}

impl<F: Field + Encoding> LinearForm<F> for MultilinearExtension<F> {
    fn size(&self) -> usize {
        1 << self.point.len()
    }

    fn is_succinct(&self) -> bool {
        true
    }

    fn mle_evaluate(&self, point: &[F]) -> F {
        let (padding, point) = point.split_at(point.len() - self.point.len());
        let padding = padding.iter().map(|&r| F::ONE - r).product();
        zip_strict(&self.point, point).fold(padding, |acc, (&l, &r)| {
            acc * (l * r + (F::ONE - l) * (F::ONE - r))
        })
    }

    fn accumulate(&self, accumulator: &mut [F], scalar: F) {
        eval_eq(accumulator, &self.point, scalar);
    }
}

impl<M: Embedding> Evaluate<M> for MultilinearExtension<M::Target>
where
    M::Target: Encoding,
{
    fn evaluate(&self, embedding: &M, vector: &[M::Source]) -> M::Target {
        mixed_multilinear_extend(embedding, vector, &self.point)
    }
}

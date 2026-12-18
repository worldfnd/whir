//! Interleaved Reed-Solomon Commitment Protocol
//!
//! Commits to a `num_vectors` by `vector_size` matrix over `F`.
//!
//! This will be reshaped into a `vector_size / interleaving_depth` by
//! `num_vectors * interleaving_depth` matrix. Then each row is encoded
//! using an NTT friendly Reed-Solomon code to produce a `num_vectors * interleaving_depth`
//! by `codeword_size` matrix. This matrix is committed using the [`matrix_commit`] protocol.
//!
//! On opening the commitment, the protocol randomly selects `in_domain_samples` rows and opens
//! them using the [`matrix_commit`] protocol. Sampling is done with replacement, so may produce
//! fewer than `in_domain_samples` distinct rows.
//!
use std::{fmt, num::NonZeroUsize};

use ark_ff::{AdditiveGroup, Field};
use ark_std::rand::{distributions::Standard, prelude::Distribution};
use serde::{Deserialize, Serialize};
use thiserror::Error;
#[cfg(feature = "tracing")]
use tracing::instrument;

use crate::{
    algebra::{dot, embedding::Embedding, fields::FieldWithSize, lift, ntt},
    buffer::{Buffer, BufferMath, BufferOps},
    decoding::{decoding_bounds, decoding_distance, DecodingRegime},
    engines::EngineId,
    hash::engine_supports,
    protocols::{challenge_indices::challenge_indices, matrix_commit},
    transcript::{
        Codec, DuplexSpongeInit, DuplexSpongeInterface, ProverMessage, ProverState,
        VerificationResult, VerifierMessage, VerifierState,
    },
    type_info::Typed,
    utils::zip_strict,
};

/// Commit to vectors over an fft-friendly field F
#[must_use]
#[derive(Clone, PartialEq, Eq, Debug, Hash, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Config<M: Embedding> {
    /// Embedding into a (larger) field used for weights and drawing challenges.
    embedding: Typed<M>,

    /// The number of vectors to commit to in one operation.
    num_vectors: usize,

    /// The number of coefficients in each vector.
    vector_size: usize,

    /// The number of Reed-Solomon evaluation points.
    codeword_length: usize,

    /// The number of independent codewords that are interleaved together.
    interleaving_depth: usize,

    /// The matrix commitment configuration.
    matrix_commit: matrix_commit::Config<M::Source>,

    /// Reed–Solomon decoding policy; its canonical slack follows the actual rate.
    regime: DecodingRegime,

    /// The number of in-domain samples.
    in_domain_samples: NonZeroUsize,

    /// Whether to sort and deduplicate the in-domain samples.
    ///
    /// Deduplication can slightly reduce proof size and prover/verifier
    /// complexity, but it makes transcript pattern and control flow
    /// non-deterministic.
    deduplicate_in_domain: bool,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, Default, Serialize, Deserialize)]
#[must_use]
pub struct Witness<F: Field> {
    pub matrix: Buffer<F>,
    pub matrix_witness: matrix_commit::Witness,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, Default, Serialize, Deserialize)]
#[must_use]
pub struct Commitment {
    pub matrix_commitment: matrix_commit::Commitment,
}

/// Interleaved Reed-Solomon code.
///
/// Used for out- and in-domain samples.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize, Default)]
pub struct Evaluations<F> {
    /// Evaluation points for the RS code.
    pub points: Vec<F>,

    /// Matrix of codewords for each row.
    pub matrix: Buffer<F>,
}

/// Named-field inputs to [`Config::new`] / [`Config::try_new`].
///
/// `num_vectors`, `vector_size`, and `interleaving_depth` share a primitive
/// type; named construction keeps call sites swap-proof.
#[derive(Debug, Clone, Copy)]
pub struct IrsParams {
    pub security_target: f64,
    pub decoding_regime: DecodingRegime,
    pub hash_id: EngineId,
    pub num_vectors: usize,
    pub vector_size: usize,
    pub interleaving_depth: usize,
    pub rate: f64,
}

/// Why [`Config::try_new`] rejected its [`IrsParams`].
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum IrsParamsError {
    /// `interleaving_depth` is zero or does not divide `vector_size`, or the
    /// committed matrix size overflows `usize`.
    #[error("invalid IRS dimensions")]
    InvalidDimensions,
    /// The requested rate is not in `(0, 1]`.
    #[error("rate {rate} is not in (0, 1]")]
    InvalidRate { rate: f64 },
    /// The security target is negative or not finite.
    #[error("security target {target} is not a finite non-negative number")]
    InvalidSecurityTarget { target: f64 },
    /// No NTT engine is registered for the field.
    #[error("no NTT engine for the field")]
    UnsupportedField,
    /// The computed codeword length exceeds the NTT engine's supported order.
    #[error("codeword length {length} exceeds the NTT engine's supported order")]
    CodewordTooLong { length: usize },
    /// The effective rate leaves no decoding distance (`1 − δ ≥ 1`), so no
    /// number of queries gives soundness.
    #[error("rate {rate} is too high for query soundness")]
    RateTooHigh { rate: f64 },
    /// The hash engine is not registered or cannot hash 64-byte Merkle nodes.
    #[error("hash engine cannot hash Merkle nodes")]
    UnsupportedHash,
}

impl<M: Embedding> Config<M> {
    /// Panicking version of [`Config::try_new`] for call sites that construct
    /// from already-vetted parameters.
    ///
    /// # Panics
    ///
    /// If [`Config::try_new`] returns an error.
    pub fn new(params: IrsParams) -> Self
    where
        M: Default,
    {
        Self::try_new(params).expect("IRS config construction failed")
    }

    /// # Errors
    ///
    /// [`IrsParamsError`] when the parameters do not describe a sound,
    /// representable code.
    pub fn try_new(params: IrsParams) -> Result<Self, IrsParamsError>
    where
        M: Default,
    {
        let IrsParams {
            security_target,
            decoding_regime,
            hash_id,
            num_vectors,
            vector_size,
            interleaving_depth,
            rate,
        } = params;
        if interleaving_depth == 0 || !vector_size.is_multiple_of(interleaving_depth) {
            return Err(IrsParamsError::InvalidDimensions);
        }
        if !(rate > 0.0 && rate <= 1.0) {
            return Err(IrsParamsError::InvalidRate { rate });
        }
        let message_length = vector_size / interleaving_depth;
        // `interleaved_encode` requires `codeword_length` to divide the NTT
        // root order, so round the codeword up to the next supported order.
        #[allow(clippy::cast_sign_loss)]
        let codeword_length = {
            let target = (message_length as f64 / rate).ceil() as usize;
            ntt::NTT
                .get::<M::Source>()
                .ok_or(IrsParamsError::UnsupportedField)?
                .next_order(target)
                .ok_or(IrsParamsError::CodewordTooLong { length: target })?
        };
        let num_cols = interleaving_depth
            .checked_mul(num_vectors)
            .ok_or(IrsParamsError::InvalidDimensions)?;
        num_cols
            .checked_mul(codeword_length)
            .ok_or(IrsParamsError::InvalidDimensions)?;
        // Leaves and Merkle nodes share `hash_id`; nodes are 64 bytes.
        if !engine_supports(hash_id, 64) {
            return Err(IrsParamsError::UnsupportedHash);
        }
        let rate = message_length as f64 / codeword_length as f64;

        let in_domain_samples = num_in_domain_queries(decoding_regime, security_target, rate)?;

        Ok(Self {
            embedding: Typed::<M>::default(),
            num_vectors,
            vector_size,
            codeword_length,
            interleaving_depth,
            matrix_commit: matrix_commit::Config::with_hash(hash_id, codeword_length, num_cols),
            regime: decoding_regime,
            in_domain_samples,
            deduplicate_in_domain: false,
        })
    }

    pub const fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    /// The source shape for each half of a jointly folded witness.
    pub(crate) fn pair_half(&self) -> Option<Self> {
        if self.num_vectors != 1
            || !self.vector_size.is_power_of_two()
            || !self.interleaving_depth.is_power_of_two()
            || self.interleaving_depth < 2
            || self.interleaving_depth > self.vector_size
            || self.matrix_commit.num_rows() != self.codeword_length
            || self.matrix_commit.num_cols != self.interleaving_depth
        {
            return None;
        }
        let mut half = self.clone();
        half.vector_size /= 2;
        half.interleaving_depth /= 2;
        half.matrix_commit.num_cols /= 2;
        Some(half)
    }

    pub const fn vector_size(&self) -> usize {
        self.vector_size
    }

    pub const fn codeword_length(&self) -> usize {
        self.codeword_length
    }

    pub const fn interleaving_depth(&self) -> usize {
        self.interleaving_depth
    }

    pub const fn regime(&self) -> DecodingRegime {
        self.regime
    }

    pub const fn in_domain_samples(&self) -> usize {
        self.in_domain_samples.get()
    }

    pub const fn deduplicate_in_domain(&self) -> bool {
        self.deduplicate_in_domain
    }

    #[cfg(all(test, debug_assertions))]
    pub(crate) const fn set_in_domain_samples_for_test(&mut self, in_domain_samples: usize) {
        self.in_domain_samples = NonZeroUsize::new(in_domain_samples).unwrap();
    }

    pub const fn num_cols(&self) -> usize {
        self.matrix_commit.num_cols
    }

    pub const fn size(&self) -> usize {
        self.matrix_commit.size()
    }

    pub fn embedding(&self) -> &M {
        &self.embedding
    }

    pub const fn num_messages(&self) -> usize {
        self.interleaving_depth * self.num_vectors
    }

    pub fn message_length(&self) -> usize {
        assert!(self.vector_size.is_multiple_of(self.interleaving_depth));
        self.vector_size / self.interleaving_depth
    }

    pub fn evaluation_points(&self, indices: &[usize]) -> Vec<M::Source> {
        ntt::evaluation_points::<M::Source>(self.message_length(), self.codeword_length, indices)
    }

    pub fn rate(&self) -> f64 {
        self.message_length() as f64 / self.codeword_length as f64
    }

    fn decoding(&self) -> [f64; 3] {
        decoding_bounds(
            self.regime,
            self.rate(),
            self.message_length(),
            M::Target::field_size_bits(),
        )
    }

    /// Compute a list size bound.
    pub fn list_size(&self) -> f64 {
        self.decoding()[0]
    }

    /// Round-by-round soundness of the in-domain queries in bits.
    pub fn rbr_queries(&self) -> f64 {
        // Query error is (1 - δ)^q in bits = -q · log2(1 - δ).
        -(self.in_domain_samples() as f64) * decoding_distance(self.regime, self.rate())
    }

    /// Round-by-round soundness of the proximity-gaps fold in bits.
    /// See WHIR Theorem 4.8.
    pub fn rbr_soundness_fold_prox_gaps(&self) -> f64 {
        -self.decoding()[2]
    }

    /// Commit to one or more vectors.
    #[cfg_attr(feature = "tracing", instrument(skip_all, fields(self = %self)))]
    pub fn commit<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        vectors: &[&Buffer<M::Source>],
    ) -> Witness<M::Source>
    where
        Standard: Distribution<M::Source>,
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        M::Target: Codec,
    {
        // Validate config
        assert!((self.vector_size).is_multiple_of(self.interleaving_depth));
        assert_eq!(self.matrix_commit.num_rows(), self.codeword_length);
        assert_eq!(self.matrix_commit.num_cols, self.num_messages());

        // Validate input
        assert_eq!(vectors.len(), self.num_vectors);
        assert!(vectors.iter().all(|p| p.len() == self.vector_size));

        let matrix = {
            let segments = [ntt::PolynomialSegment::from_rows(
                vectors,
                self.interleaving_depth,
            )];
            let polynomials = ntt::Polynomials::from_segments(&segments);
            ntt::interleaved_rs_encode(polynomials, self.codeword_length)
        };

        // Commit to the matrix
        let matrix_witness = self.matrix_commit.commit(prover_state, &matrix);

        Witness {
            matrix,
            matrix_witness,
        }
    }

    /// Receive a commitment to one or more vectors.
    #[cfg_attr(feature = "tracing", instrument(skip_all, fields(self = %self)))]
    pub fn receive_commitment<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
    ) -> VerificationResult<Commitment>
    where
        H: DuplexSpongeInterface<U = u8>,
        M::Target: Codec,
    {
        let matrix_commitment = self.matrix_commit.receive_commitment(verifier_state)?;
        Ok(Commitment { matrix_commitment })
    }

    /// Opens the commitment and returns the evaluations of the vectors.
    ///
    /// Constraints are returned as a pair of evaluation point and values
    /// for each row.
    ///
    /// When there are multiple openings, the evaluation matrices will
    /// be horizontally concatenated.
    #[cfg_attr(feature = "tracing", instrument(skip_all, fields(self = %self)))]
    pub fn open<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        witnesses: &[&Witness<M::Source>],
    ) -> Evaluations<M::Source>
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        M::Source: ProverMessage,
    {
        for witness in witnesses {
            assert_eq!(witness.matrix.len(), self.size());
        }

        // Get in-domain openings
        let (indices, points) = self.in_domain_challenges(prover_state);

        // For each commitment, send the selected rows to the verifier
        // and collect them in the evaluation matrix.
        let stride = witnesses.len() * self.num_cols();
        let mut matrix = vec![M::Source::ZERO; indices.len() * stride];
        let mut matrix_col_offset = 0;
        for witness in witnesses {
            let submatrix = witness.matrix.read_rows(self.num_cols(), &indices);
            if self.num_cols() != 0 {
                for (point_index, row) in submatrix.chunks_exact(self.num_cols()).enumerate() {
                    let matrix_row = &mut matrix[point_index * stride..(point_index + 1) * stride];
                    matrix_row[matrix_col_offset..matrix_col_offset + self.num_cols()]
                        .copy_from_slice(row);
                }
            }
            prover_state.prover_hints(&submatrix);
            self.matrix_commit
                .open(prover_state, &witness.matrix_witness, &indices);
            matrix_col_offset += self.num_cols();
        }

        Evaluations {
            points,
            matrix: Buffer::from(matrix),
        }
    }

    /// Verifies one or more openings and returns the in-domain evaluations.
    ///
    /// **Note.** This does not verify the out-of-domain evaluations.
    #[cfg_attr(feature = "tracing", instrument(skip_all, fields(self = %self)))]
    pub fn verify<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        commitments: &[&Commitment],
    ) -> VerificationResult<Evaluations<M::Source>>
    where
        H: DuplexSpongeInterface<U = u8>,
        M::Source: ProverMessage,
    {
        // Get in-domain openings
        let (indices, points) = self.in_domain_challenges(verifier_state);

        // Receive (as a hint) a matrix of all the columns of all the commitments
        // corresponding to the in-domain opening rows.
        let stride = commitments.len() * self.num_cols();
        let mut matrix = vec![M::Source::ZERO; indices.len() * stride];
        let mut matrix_col_offset = 0;
        for commitment in commitments {
            let submatrix: Vec<M::Source> =
                verifier_state.prover_hints_vec(indices.len() * self.num_cols())?;
            self.matrix_commit.verify(
                verifier_state,
                &commitment.matrix_commitment,
                &indices,
                &submatrix,
            )?;
            // Horizontally concatenate matrices.
            if stride != 0 && self.num_cols() != 0 {
                for (dst, src) in zip_strict(
                    matrix.chunks_exact_mut(stride),
                    submatrix.chunks_exact(self.num_cols()),
                ) {
                    dst[matrix_col_offset..matrix_col_offset + self.num_cols()]
                        .copy_from_slice(src);
                }
            }
            matrix_col_offset += self.num_cols();
        }
        Ok(Evaluations {
            points,
            matrix: Buffer::from(matrix),
        })
    }

    fn in_domain_challenges<T>(&self, transcript: &mut T) -> (Vec<usize>, Vec<M::Source>)
    where
        T: VerifierMessage,
    {
        // Get in-domain openings
        let indices = challenge_indices(
            transcript,
            self.codeword_length,
            self.in_domain_samples(),
            self.deduplicate_in_domain,
        );
        let points = self.evaluation_points(&indices);
        (indices, points)
    }
}

impl<F: Field> Evaluations<F> {
    pub const fn num_points(&self) -> usize {
        self.points.len()
    }

    pub fn num_columns(&self) -> usize {
        self.matrix
            .len()
            .checked_div(self.num_points())
            .unwrap_or_default()
    }

    pub fn rows(&self) -> impl Iterator<Item = &[F]> {
        let cols = self.num_columns();
        let matrix = self.matrix.to_slice();
        (0..self.num_points()).map(move |i| &matrix[i * cols..(i + 1) * cols])
    }

    pub fn lift<M>(&self, embedding: &M) -> Evaluations<M::Target>
    where
        M: Embedding<Source = F>,
    {
        Evaluations {
            points: lift(embedding, &self.points),
            matrix: Buffer::from(lift(embedding, self.matrix.to_slice())),
        }
    }

    /// Reduce each row against host `weights`, yielding one value per point.
    /// Host-side; used by the verifiers.
    pub fn values<'a>(&'a self, weights: &'a [F]) -> impl 'a + Iterator<Item = F> {
        self.rows().map(|row| dot(weights, row))
    }

    /// Reduce each row against resident `weights` through `embedding`, yielding
    /// one resident target-field value per point. An [`Identity`](crate::algebra::embedding::Identity)
    /// embedding covers the same-field case, so prover code has one path for
    /// both same- and mixed-field reductions.
    pub fn values_buffer<M>(&self, embedding: &M, weights: &Buffer<M::Target>) -> Buffer<M::Target>
    where
        M: Embedding<Source = F>,
    {
        let num_points = self.num_points();
        if num_points == 0 {
            assert!(self.matrix.is_empty(), "evaluation matrix has no points");
            return Buffer::zeros(num_points);
        }
        assert_eq!(
            self.matrix.len() % num_points,
            0,
            "evaluation matrix dimensions mismatch"
        );
        let num_columns = self.matrix.len() / num_points;
        assert_eq!(
            weights.len(),
            num_columns,
            "evaluation weights must match matrix columns"
        );
        if num_columns == 0 {
            return Buffer::zeros(num_points);
        }
        self.matrix.mixed_mat_vec(embedding, weights)
    }
}

impl<M: Embedding> fmt::Display for Config<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "size {}×{}/{}",
            self.num_vectors, self.vector_size, self.interleaving_depth,
        )?;
        write!(f, " rate 2⁻{:.2}", -self.rate().log2())?;
        write!(f, " samples {} in-domain", self.in_domain_samples)
    }
}

/// Return the number of in-domain queries.
///
/// Always ≥ 1 — the type carries that invariant so callers don't need to
/// re-prove it locally.
///
/// # Errors
///
/// [`IrsParamsError::InvalidSecurityTarget`] for a negative or non-finite
/// target, and [`IrsParamsError::RateTooHigh`] when the rate leaves no
/// decoding distance.
// TODO: A method with cleaner abstraction.
#[allow(clippy::cast_sign_loss)]
pub(crate) fn num_in_domain_queries(
    decoding_regime: DecodingRegime,
    security_target: f64,
    rate: f64,
) -> Result<NonZeroUsize, IrsParamsError> {
    // A NaN or infinite target would saturate `q` below instead of failing.
    if !(security_target.is_finite() && security_target >= 0.0) {
        return Err(IrsParamsError::InvalidSecurityTarget {
            target: security_target,
        });
    }
    // Query error is (1 - δ)^q in bits = -q · log2(1 - δ).
    let log_one_minus_delta = decoding_distance(decoding_regime, rate);
    // Query soundness requires a positive decoding distance (1 − δ < 1). Near
    // rate 1 (Johnson and Capacity add 5% slack, so already below rate 1)
    // `1 − δ ≥ 1`, so `log_one_minus_delta ≥ 0` and the division below is by a
    // non-positive number: `ceil() as usize` then saturates to 0 and the
    // `NonZeroUsize` clamp silently yields q = 1 — a single query with almost
    // no soundness. Reject instead.
    if log_one_minus_delta.is_nan() || log_one_minus_delta >= 0.0 {
        return Err(IrsParamsError::RateTooHigh { rate });
    }
    let q = (security_target / -log_one_minus_delta).ceil() as usize;
    Ok(NonZeroUsize::new(q).unwrap_or(NonZeroUsize::MIN))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::iter;

    use ark_std::rand::{
        distributions::Standard, prelude::Distribution, rngs::StdRng, SeedableRng,
    };
    use proptest::{bool, prelude::Strategy, proptest, sample::select, strategy::Just};

    use super::*;
    use crate::{
        algebra::{
            embedding::{Basefield, Compose, Frobenius, Identity},
            fields,
            ntt::NTT,
            random_vector, univariate_evaluate,
        },
        hash::{BLAKE3, COPY},
        transcript::{codecs::U64, DomainSeparator},
    };

    #[test]
    fn query_counts_preserve_subnormal_and_boundary_rates() {
        for (regime, tiny_count, quarter_count) in [
            (DecodingRegime::Unique, 80, 118),
            (DecodingRegime::Johnson, 1, 87),
            (DecodingRegime::Capacity, 1, 42),
        ] {
            for rate in [f64::from_bits(1), f64::MIN_POSITIVE] {
                assert_eq!(
                    num_in_domain_queries(regime, 80.0, rate).unwrap().get(),
                    tiny_count
                );
            }
            assert_eq!(
                num_in_domain_queries(regime, 80.0, 0.25).unwrap().get(),
                quarter_count
            );
            assert_eq!(
                num_in_domain_queries(regime, 80.0, 1.0),
                Err(IrsParamsError::RateTooHigh { rate: 1.0 })
            );
        }
    }

    #[test]
    fn try_new_rejects_copy_hash_for_single_leaf_tree() {
        // A zero-length vector gives a 1-leaf tree with no node layers.
        let result = Config::<Identity<fields::Field64>>::try_new(IrsParams {
            security_target: 40.0,
            decoding_regime: DecodingRegime::Johnson,
            hash_id: COPY,
            num_vectors: 1,
            vector_size: 0,
            interleaving_depth: 1,
            rate: 0.5,
        });
        assert_eq!(result, Err(IrsParamsError::UnsupportedHash));
    }

    #[test]
    fn deserialize_rejects_zero_in_domain_samples() {
        let config = Config::<Identity<fields::Field64>>::new(IrsParams {
            security_target: 40.0,
            decoding_regime: DecodingRegime::Johnson,
            hash_id: BLAKE3,
            num_vectors: 1,
            vector_size: 8,
            interleaving_depth: 1,
            rate: 0.5,
        });
        let mut value = serde_json::to_value(&config).unwrap();
        value["in_domain_samples"] = serde_json::json!(0);
        assert!(serde_json::from_value::<Config<Identity<fields::Field64>>>(value).is_err());
    }

    impl<M: Embedding> Config<M> {
        pub fn arbitrary(
            embedding: M,
            num_vectors: usize,
            vector_size: usize,
            interleaving_depth: usize,
        ) -> impl Strategy<Value = Self> {
            assert!(interleaving_depth != 0);
            assert!(vector_size.is_multiple_of(interleaving_depth));
            let message_length = vector_size / interleaving_depth;

            // Compute supported NTT domains for F
            let engine = NTT.get::<M::Source>().expect("Unsupported field");
            let valid_codeword_lengths =
                iter::successors(engine.next_order(message_length), |size| {
                    engine.next_order(*size + 1)
                })
                .filter(|n| n.is_power_of_two()) // TODO: Remove filter.
                .take(4)
                .collect::<Vec<_>>();
            let codeword_length = select(valid_codeword_lengths);

            // Combine with a matrix commitment config
            let codeword_matrix = codeword_length.prop_flat_map(move |codeword_length| {
                (
                    Just(codeword_length),
                    matrix_commit::tests::config::<M::Source>(
                        codeword_length,
                        interleaving_depth * num_vectors,
                    ),
                )
            });

            (codeword_matrix, 1_usize..=10, bool::ANY).prop_map(
                move |(
                    (codeword_length, matrix_commit),
                    in_domain_samples,
                    deduplicate_in_domain,
                )| {
                    Self {
                        embedding: Typed::new(embedding.clone()),
                        num_vectors,
                        vector_size,
                        codeword_length,
                        interleaving_depth,
                        matrix_commit,
                        regime: DecodingRegime::Unique,
                        in_domain_samples: NonZeroUsize::new(in_domain_samples).unwrap(),
                        deduplicate_in_domain,
                    }
                },
            )
        }
    }

    fn test<M: Embedding>(seed: u64, config: &Config<M>)
    where
        M::Source: ProverMessage,
        M::Target: Codec,
        Standard: Distribution<M::Source> + Distribution<M::Target>,
    {
        crate::test_utils::init();

        // Pseudo-random Instance
        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut rng = StdRng::seed_from_u64(seed);
        let vectors = (0..config.num_vectors)
            .map(|_| random_vector(&mut rng, config.vector_size))
            .collect::<Vec<_>>();

        // TODO: Multiple commitments and openings.

        // Prover
        let mut prover_state = ProverState::new_std(&ds);
        let vector_buffers = vectors
            .iter()
            .map(|v| Buffer::from(v.as_slice()))
            .collect::<Vec<_>>();
        let vector_refs = vector_buffers.iter().collect::<Vec<_>>();
        let witness = config.commit(&mut prover_state, &vector_refs);
        let in_domain_evals = config.open(&mut prover_state, &[&witness]);
        if config.deduplicate_in_domain {
            // Sorting is over index order, not points
            assert!(in_domain_evals.points.len() <= config.in_domain_samples());
            assert!({
                let mut unique = in_domain_evals.points.clone();
                unique.sort_unstable();
                unique.dedup();
                unique.len() == in_domain_evals.points.len()
            });
        } else {
            assert_eq!(in_domain_evals.points.len(), config.in_domain_samples());
        }
        assert_eq!(
            in_domain_evals.matrix.len(),
            in_domain_evals.points.len() * config.num_vectors * config.interleaving_depth
        );
        if config.num_vectors > 0 {
            let base = config.vector_size / config.interleaving_depth;
            for (point, evals) in zip_strict(
                &in_domain_evals.points,
                in_domain_evals
                    .matrix
                    .to_slice()
                    .chunks_exact(config.num_vectors * config.interleaving_depth),
            ) {
                let expected_iter = vectors.iter().flat_map(|poly| {
                    (0..config.interleaving_depth).map(|j| {
                        // coefficients in the contiguous block for this interleaving index
                        let start = j * base;
                        let coeffs: Vec<_> = poly.iter().copied().skip(start).take(base).collect();
                        univariate_evaluate(&coeffs, *point)
                    })
                });
                for (expected, got) in zip_strict(expected_iter, evals.iter()) {
                    assert_eq!(expected, *got);
                }
            }
        }
        let proof = prover_state.proof();

        // Verifier
        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut verifier_state).unwrap();
        let verifier_in_domain_evals = config.verify(&mut verifier_state, &[&commitment]).unwrap();
        assert_eq!(&verifier_in_domain_evals, &in_domain_evals);
        verifier_state.check_eof().unwrap();
    }

    fn proptest<M: Embedding>(embedding: &M)
    where
        M::Source: ProverMessage,
        M::Target: Codec,
        Standard: Distribution<M::Source> + Distribution<M::Target>,
    {
        let valid_sizes = (1..=1024)
            .filter(|&n| ntt::next_order::<M::Source>(n) == Some(n))
            .collect::<Vec<_>>();
        let size = select(valid_sizes);

        let config = (0_usize..=3, size, 1_usize..=10).prop_flat_map(
            |(num_vectors, size, interleaving_depth)| {
                Config::arbitrary(
                    embedding.clone(),
                    num_vectors,
                    size * interleaving_depth,
                    interleaving_depth,
                )
            },
        );
        proptest!(|(
            seed: u64,
            config in config,
        )| {
            test(seed, &config);
        });
    }

    #[test]
    fn test_field64_1() {
        proptest(&Identity::<fields::Field64>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_2() {
        proptest(&Identity::<fields::Field64_2>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_3() {
        proptest(&Identity::<fields::Field64_3>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field128() {
        proptest(&Identity::<fields::Field128>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field192() {
        proptest(&Identity::<fields::Field192>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field256() {
        proptest(&Identity::<fields::Field256>::new());
    }

    #[test]
    fn test_basefield_field64_2() {
        proptest(&Basefield::<fields::Field64_2>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_basefield_field64_3() {
        proptest(&Basefield::<fields::Field64_3>::new());
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_base_frob_field64_3() {
        let embedding = Compose::new(Basefield::<fields::Field64_3>::new(), Frobenius::new(2));
        proptest(&embedding);
    }
}

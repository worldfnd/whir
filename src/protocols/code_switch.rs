//! Code-switching IOR: R_{C, sl} → R_{C', sl'}
//!
//! Reduces a proximity claim about oracle f (source code C) to a proximity
//! claim about oracle g (target code C').

use std::fmt;

use ark_ff::{AdditiveGroup, Field};
use ark_std::rand::{distributions::Standard, prelude::Distribution};
use serde::Serialize;
#[cfg(feature = "tracing")]
use tracing::instrument;

use crate::{
    algebra::{
        dot,
        embedding::{Embedding, Identity},
        eq_weights, lift, mixed_dot,
    },
    buffer::{Buffer, BufferMath, BufferOps},
    protocols::{
        geometric_challenge::{geometric_challenge, geometric_challenge_groups_with_offset},
        irs_commit::{Commitment as IrsCommitment, Config as IrsConfig, Witness as IrsWitness},
        proof_of_work,
    },
    transcript::{
        Codec, DuplexSpongeInit, DuplexSpongeInterface, ProverMessage, ProverState,
        VerificationResult, VerifierMessage, VerifierState,
    },
    verify,
};

/// Code-switching IOR config.
#[must_use]
#[derive(Clone, PartialEq, Eq, Debug, Hash, Serialize)]
#[serde(bound = "")]
pub struct Config<'a, M: Embedding> {
    source: &'a IrsConfig<M>,
    target: &'a IrsConfig<Identity<M::Target>>,
    out_domain_samples: usize,
    pow: proof_of_work::Config,
}

/// Prover output from the code-switch.
#[must_use]
#[derive(Clone, Debug)]
pub struct Witness<F: Field> {
    pub message: Buffer<F>,
    pub target_witness: IrsWitness<F>,
    /// Public aggregation weights, also used by callers carrying mask claims.
    pub update: CovectorUpdateParams<F>,
}

/// Mutable claim state threaded through `prove`/`verify`: a covector paired
/// with the running sum `μ` such that `μ = ⟨vector, covector⟩` after each
/// protocol step.
pub struct Claim<'a, F: Field> {
    pub covector: &'a mut Buffer<F>,
    pub sum: &'a mut F,
}

/// Verifier output from the code-switch.
pub type Commitment = IrsCommitment;

/// Code-switch aggregation weights and evaluation points.
///
/// Returned in [`Witness::update`] and during verification.
/// Callers use these to update implicit kernels and carried mask claims.
#[must_use]
#[derive(Clone, Debug)]
pub struct CovectorUpdateParams<F: Field> {
    /// The `original_sl_coeff` that would have scaled the covector.
    pub original_sl_coeff: F,
    /// RLC coefficients for each OOD constraint.
    pub ood_rlc_coeffs: Vec<F>,
    /// OOD evaluation points (alpha_i).
    pub ood_eval_points: Vec<F>,
    /// RLC coefficients for each in-domain constraint.
    pub in_domain_rlc_coeffs: Vec<F>,
    /// In-domain evaluation points (omega_j, already lifted via embedding).
    pub in_domain_eval_points: Vec<F>,
}

impl<'a, M: Embedding> Config<'a, M> {
    /// Create a code-switch config.
    pub fn new(
        source_config: &'a IrsConfig<M>,
        target_config: &'a IrsConfig<Identity<M::Target>>,
        out_domain_samples: usize,
        pow: proof_of_work::Config,
    ) -> Self {
        assert_eq!(
            source_config.num_vectors(),
            1,
            "code-switch requires a single source vector"
        );
        assert_eq!(
            target_config.num_vectors(),
            1,
            "code-switch requires a single target vector"
        );
        // Construction 9.7 needs at least one OOD challenge; unique-decoding
        // Standard mode (`t_ood = 0`) is incompatible with code-switch.
        assert!(
            out_domain_samples > 0,
            "code-switch requires t_ood ≥ 1 (Construction 9.7)",
        );
        // Target encodes one polynomial of length ℓ = source.message_length()
        // under C' = D^{ι_t}. The IRS splits the input of length ℓ into ι_t
        // parallel slices of length ℓ/ι_t, each encoded under D.
        assert_eq!(
            target_config.vector_size(),
            source_config.message_length(),
            "target vector_size must equal source message_length (target encodes one polynomial of length ℓ)"
        );
        assert!(
            target_config.interleaving_depth().is_power_of_two(),
            "target.interleaving_depth must be a power of 2"
        );
        assert!(
            source_config.interleaving_depth().is_power_of_two(),
            "source.interleaving_depth must be a power of 2"
        );
        assert_eq!(
            source_config.mask_length(),
            0,
            "code-switch source must not carry IRS randomness",
        );

        Self {
            source: source_config,
            target: target_config,
            out_domain_samples,
            pow,
        }
    }

    pub const fn source(&self) -> &'a IrsConfig<M> {
        self.source
    }

    pub const fn target(&self) -> &'a IrsConfig<Identity<M::Target>> {
        self.target
    }

    pub const fn out_domain_samples(&self) -> usize {
        self.out_domain_samples
    }

    pub const fn pow(&self) -> proof_of_work::Config {
        self.pow
    }

    /// Length of the covector for this code-switch.
    pub fn covector_length(&self) -> usize {
        self.source.message_length()
    }

    fn debug_assert_source_parameters(&self, committed_source: &IrsConfig<M>) {
        // Separate commitments may have fewer columns, but must use the same
        // polynomial lengths, evaluation domain, and query parameters.
        debug_assert_eq!(
            (
                committed_source.num_vectors(),
                committed_source.message_length(),
                committed_source.mode(),
                committed_source.codeword_length(),
                committed_source.in_domain_samples(),
                committed_source.deduplicate_in_domain(),
                committed_source.regime(),
            ),
            (
                self.source.num_vectors(),
                self.source.message_length(),
                self.source.mode(),
                self.source.codeword_length(),
                self.source.in_domain_samples(),
                self.source.deduplicate_in_domain(),
                self.source.regime(),
            ),
            "committed source polynomial and query parameters must match source"
        );
    }

    /// Prove the code-switch.
    ///
    /// # Soundness-critical inputs
    ///
    /// `folding_randomness` is the **sumcheck folding randomness `γ`** that
    /// was sampled from the verifier in the preceding sumcheck protocol
    /// (Construction 6.3, p.37-38). It must be the same `γ` the verifier
    /// derived from the transcript — it is NOT caller-supplied randomness.
    ///
    /// Used by the verifier to collapse ι_s parallel codeword columns into a
    /// single value of `Fold(f, γ)` via `eq_weights(γ)`. Passing different
    /// randomness here breaks IOR completeness; passing locally-sampled
    /// randomness breaks Fiat-Shamir soundness in the composed protocol.
    ///
    /// `message` is `Fold(f, γ)`, the post-sumcheck polynomial of length
    /// `source.message_length()`.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub(crate) fn prove<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        message: Buffer<M::Target>,
        committed_source: &IrsConfig<M>,
        witnesses: Vec<IrsWitness<M::Source>>,
        claim: Claim<'_, M::Target>,
        folding_randomness: &[M::Target],
    ) -> Witness<M::Target>
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        Standard: Distribution<M::Target>,
        M::Target: Codec,
        M::Source: ProverMessage,
    {
        self.debug_assert_source_parameters(committed_source);
        let Claim { covector, sum } = claim;
        assert_eq!(message.len(), self.source.message_length());
        assert_eq!(covector.len(), self.covector_length());
        assert_eq!(
            1 << folding_randomness.len(),
            self.source.interleaving_depth(),
            "folding_randomness must have length log2(source.interleaving_depth) ({} != log2({}))",
            folding_randomness.len(),
            self.source.interleaving_depth(),
        );

        // Step 1: g := Enc_{C'}(f, r') — Construction 9.7 Step 1, p.55
        let target_witness = self.target.commit(prover_state, &[&message]);

        // Step 2-3: OOD challenge + answers — Construction 9.7 Steps 2-3, p.55
        let ood_points: Vec<M::Target> = prover_state.verifier_message_vec(self.out_domain_samples);
        let ood_answers = Self::send_ood_answers(prover_state, &message, &ood_points);

        // Grind the in-domain query and batching gap between Steps 3 and 4
        // (Construction 9.7, p.55), after OOD answers are fixed and before
        // query indices and batching challenges are drawn.
        self.pow.prove(prover_state);

        // Step 4: in-domain queries — Construction 9.7 Step 4, p.55
        assert_eq!(
            committed_source.interleaving_depth() * witnesses.len(),
            self.source.interleaving_depth()
        );
        let witness_refs: Vec<_> = witnesses.iter().collect();
        let source_evaluations = committed_source.open(prover_state, &witness_refs);
        // Release both source matrices before the remaining arithmetic.
        drop(witnesses);
        let collapse_weights = Buffer::<M::Target>::eq_weights(folding_randomness);
        let collapsed_values =
            source_evaluations.values_buffer(self.source.embedding(), &collapse_weights);

        // Step 4.1: batching — Construction 9.7 Step 4, p.55
        let num_ood = self.out_domain_samples;
        let num_in_domain = source_evaluations.points.len();
        let (batching_base, batching_coeffs) = geometric_challenge_groups_with_offset::<_, M::Target>(
            prover_state,
            1,
            &[num_ood, num_in_domain],
        );
        let mut batching_coeffs = batching_coeffs.into_iter();

        // x⁰ belongs to the original claim. OOD answers are already
        // transcript-sized host values, while their covector weights must stay
        // resident, so derive both runs from the same Fiat–Shamir base.
        let ood_rlc_coeffs = batching_coeffs.next().unwrap();
        let in_domain_rlc_coeffs = batching_coeffs.next().unwrap();
        let mut next_coeff = batching_base;
        let mut ood_sum = M::Target::ZERO;
        for answer in ood_answers {
            ood_sum += next_coeff * answer;
            next_coeff *= batching_base;
        }

        // Mirror verifier's sum update — Construction 9.7 Decision phase, p.55.
        *sum += ood_sum + in_domain_rlc_coeffs.dot(&collapsed_values);

        // Covector update — sl' from Completeness proof (p.55-56)
        let eval_points = lift(self.source.embedding(), &source_evaluations.points);
        Self::update_covector(
            covector,
            &ood_rlc_coeffs,
            &ood_points,
            &in_domain_rlc_coeffs,
            &eval_points,
        );

        Witness {
            message,
            target_witness,
            update: CovectorUpdateParams {
                original_sl_coeff: M::Target::ONE,
                ood_rlc_coeffs: ood_rlc_coeffs.into_vec(),
                ood_eval_points: ood_points,
                in_domain_rlc_coeffs: in_domain_rlc_coeffs.into_vec(),
                in_domain_eval_points: eval_points,
            },
        }
    }

    /// Send OOD answers `y_i = f(α_i)` and return them so the caller can reuse
    /// them for the sum update.
    fn send_ood_answers<H, R>(
        prover_state: &mut ProverState<H, R>,
        message: &Buffer<M::Target>,
        ood_points: &[M::Target],
    ) -> Vec<M::Target>
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        M::Target: Codec,
    {
        let mut answers = Vec::with_capacity(ood_points.len());
        for &point in ood_points {
            let answer = message.mixed_univariate_evaluate(&Identity::<M::Target>::new(), point);
            prover_state.prover_message(&answer);
            answers.push(answer);
        }
        answers
    }

    /// Update the resident covector. Constraint metadata is transcript-sized;
    /// only the witness-sized covector remains on the selected backend.
    fn update_covector(
        covector: &mut Buffer<M::Target>,
        ood_rlc_coeffs: &Buffer<M::Target>,
        ood_points: &[M::Target],
        in_domain_rlc_coeffs: &Buffer<M::Target>,
        in_domain_points: &[M::Target],
    ) {
        let mut points = Vec::with_capacity(ood_points.len() + in_domain_points.len());
        points.extend_from_slice(ood_points);
        points.extend_from_slice(in_domain_points);
        let scalars = ood_rlc_coeffs.concat(in_domain_rlc_coeffs);
        covector.accumulate_geometric(&points, &scalars, covector.len());
    }

    /// Verify the code-switch.
    ///
    /// `folding_randomness` is the **sumcheck folding randomness `γ`** the
    /// verifier derived from the transcript during the preceding sumcheck.
    /// It must match what the prover received from the same transcript —
    /// not caller-supplied randomness. See `prove` doc for details.
    ///
    /// Shared transcript work: receive target commitment, verify source opening,
    /// sample batching coefficients, update `sum`. Returns the target commitment
    /// and the parameters needed to update a covector (explicitly or implicitly).
    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub(crate) fn verify_for_implicit<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        sum: &mut M::Target,
        folding_randomness: &[M::Target],
        committed_source: &IrsConfig<M>,
        commitments: &[&IrsCommitment],
    ) -> VerificationResult<(Commitment, CovectorUpdateParams<M::Target>)>
    where
        H: DuplexSpongeInterface<U = u8>,
        Standard: Distribution<M::Target>,
        M::Target: Codec,
        M::Source: ProverMessage,
    {
        self.debug_assert_source_parameters(committed_source);
        verify!(
            1usize.checked_shl(folding_randomness.len() as u32)
                == Some(self.source.interleaving_depth())
        );
        verify!(
            committed_source
                .interleaving_depth()
                .checked_mul(commitments.len())
                == Some(self.source.interleaving_depth())
        );
        let collapse_weights = eq_weights(folding_randomness);

        let target_commitment = self.target.receive_commitment(verifier_state)?;

        let ood_eval_points: Vec<M::Target> =
            verifier_state.verifier_message_vec(self.out_domain_samples);
        let ood_answers: Vec<M::Target> =
            verifier_state.prover_messages_vec(self.out_domain_samples)?;

        self.pow.verify(verifier_state)?;

        let source_evaluations = committed_source.verify(verifier_state, commitments)?;
        let collapsed_values: Vec<M::Target> = source_evaluations
            .matrix
            .to_slice()
            .chunks_exact(self.source.interleaving_depth())
            .map(|row| mixed_dot(self.source.embedding(), &collapse_weights, row))
            .collect();

        let num_ood = self.out_domain_samples;
        let num_in_domain = source_evaluations.points.len();
        let coeffs = geometric_challenge(verifier_state, 1 + num_ood + num_in_domain);
        let (&original_sl_coeff, all_rlc_coeffs) = coeffs.split_first().unwrap();
        debug_assert_eq!(original_sl_coeff, M::Target::ONE);
        let (ood_rlc_coeffs, in_domain_rlc_coeffs) = all_rlc_coeffs.split_at(num_ood);

        *sum = original_sl_coeff * *sum
            + dot(ood_rlc_coeffs, &ood_answers)
            + dot(in_domain_rlc_coeffs, &collapsed_values);

        let in_domain_eval_points = lift(self.source.embedding(), &source_evaluations.points);

        Ok((
            target_commitment,
            CovectorUpdateParams {
                original_sl_coeff,
                ood_rlc_coeffs: ood_rlc_coeffs.to_vec(),
                ood_eval_points,
                in_domain_rlc_coeffs: in_domain_rlc_coeffs.to_vec(),
                in_domain_eval_points,
            },
        ))
    }

    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub fn verify<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        sum: &mut M::Target,
        covector: &mut Buffer<M::Target>,
        folding_randomness: &[M::Target],
        commitment: &IrsCommitment,
    ) -> VerificationResult<Commitment>
    where
        H: DuplexSpongeInterface<U = u8>,
        Standard: Distribution<M::Target>,
        M::Target: Codec,
        M::Source: ProverMessage,
    {
        assert_eq!(covector.len(), self.covector_length());

        let (target_commitment, params) = self.verify_for_implicit(
            verifier_state,
            sum,
            folding_randomness,
            self.source,
            &[commitment],
        )?;

        covector.scalar_mul(params.original_sl_coeff);
        let ood_rlc_coeffs = Buffer::from(params.ood_rlc_coeffs);
        let in_domain_rlc_coeffs = Buffer::from(params.in_domain_rlc_coeffs);
        Self::update_covector(
            covector,
            &ood_rlc_coeffs,
            &params.ood_eval_points,
            &in_domain_rlc_coeffs,
            &params.in_domain_eval_points,
        );

        Ok(target_commitment)
    }
}

impl<M: Embedding> fmt::Display for Config<'_, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CodeSwitch(source={}, target={}, ood={})",
            self.source, self.target, self.out_domain_samples,
        )
    }
}

#[cfg(test)]
mod tests {
    #[cfg(debug_assertions)]
    use std::panic::catch_unwind;

    use ark_std::rand::{
        distributions::Standard, prelude::Distribution, rngs::StdRng, Rng, RngCore, SeedableRng,
    };
    use proptest::{prelude::Strategy, prop_assume, proptest, sample::select};

    use super::*;
    #[cfg(debug_assertions)]
    use crate::{
        algebra::fields::Field64,
        decoding::DecodingRegime,
        hash::BLAKE3,
        protocols::{
            irs_commit::{IrsMode, IrsParams},
            proof_of_work::Config as PowConfig,
        },
        transcript::codecs::Empty,
    };
    use crate::{
        algebra::{embedding::Identity, fields, fold_chunks, ntt, random_vector},
        transcript::{codecs::U64, DomainSeparator},
    };

    #[derive(Debug)]
    struct TestConfig<M: Embedding> {
        source: IrsConfig<M>,
        target: IrsConfig<Identity<M::Target>>,
        out_domain_samples: usize,
    }

    impl<M: Embedding> TestConfig<M> {
        fn view(&self) -> Config<'_, M> {
            Config::new(
                &self.source,
                &self.target,
                self.out_domain_samples,
                proof_of_work::Config::none(),
            )
        }

        pub fn arbitrary(embedding: M) -> impl Strategy<Value = Self>
        where
            M: Default + 'static,
        {
            // Sizes ≥ 4 to allow ι ∈ {1, 2, 4} with non-trivial message_length.
            let valid_sizes = (4..=256)
                .filter(|&n| ntt::next_order::<M::Source>(n) == Some(n))
                .filter(|&n| n.is_power_of_two())
                .collect::<Vec<_>>();

            let scalars = (
                select(valid_sizes),
                1_usize..=5, // ood (= code-switch t_ood; ≥ 1 per Construction 9.7)
                select(vec![1_usize, 2, 4]), // ι_s (source interleaving)
            );

            scalars.prop_flat_map(move |(size, ood, iota_s)| {
                IrsConfig::arbitrary(embedding.clone(), 1, size, 0, iota_s).prop_flat_map(
                    move |source| {
                        // ι_t must divide msg_len and be a power of 2.
                        let msg_len = source.message_length();
                        let iota_t_choices: Vec<usize> = [1, 2, 4]
                            .into_iter()
                            .filter(|&i| msg_len.is_multiple_of(i))
                            .collect();

                        select(iota_t_choices).prop_flat_map(move |iota_t| {
                            // target.vector_size = ℓ; C' = D^{ι_t} where D's
                            // message length = ℓ / ι_t.
                            let target = IrsConfig::<Identity<M::Target>>::arbitrary(
                                Identity::new(),
                                1,
                                msg_len,
                                0,
                                iota_t,
                            );
                            let source = source.clone();
                            target.prop_map(move |target| Self {
                                source: source.clone(),
                                target,
                                out_domain_samples: ood,
                            })
                        })
                    },
                )
            })
        }
    }

    /// Sample folding randomness of length log2(source.interleaving_depth).
    fn sample_folding_randomness<F: Field>(
        config: &Config<'_, Identity<F>>,
        rng: &mut impl RngCore,
    ) -> Vec<F>
    where
        Standard: Distribution<F>,
    {
        let log_iota = config.source.interleaving_depth().trailing_zeros() as usize;
        random_vector(rng, log_iota)
    }

    fn test_config<F: Field + Codec>(seed: u64, config: &Config<'_, Identity<F>>)
    where
        Standard: Distribution<F>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        // Commit the full pre-fold vector of length source.vector_size
        // (= ι · message_length), which IRS encodes as ι parallel codewords.
        let f_full: Vec<F> = random_vector(&mut rng, config.source.vector_size());
        let initial_sum: F = rng.gen();

        let mut covector: Vec<F> = random_vector(&mut rng, config.source.message_length());
        covector.resize(config.covector_length(), F::ZERO);
        let mut verifier_covector = Buffer::from(covector.clone());
        let mut prover_sum = initial_sum;

        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut prover_state = ProverState::new_std(&ds);
        let f_full_buffer = Buffer::from(f_full.as_slice());
        let source_witness = config.source.commit(&mut prover_state, &[&f_full_buffer]);

        // Sample γ for sumcheck folding (length log2(ι)).
        let folding_randomness = sample_folding_randomness(config, &mut rng);
        // Post-fold message Fold(f_full, γ) of length message_length.
        let folded_message =
            fold_chunks(&f_full, config.source.message_length(), &folding_randomness);
        let folded_message_buffer = Buffer::from(folded_message.as_slice());
        let mut covector = Buffer::from(covector);

        let witness = config.prove(
            &mut prover_state,
            folded_message_buffer,
            config.source,
            vec![source_witness],
            Claim {
                covector: &mut covector,
                sum: &mut prover_sum,
            },
            &folding_randomness,
        );
        let proof = prover_state.proof();

        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let source_commitment = config
            .source
            .receive_commitment(&mut verifier_state)
            .unwrap();
        let mut verifier_sum = initial_sum;
        let _ = config
            .verify(
                &mut verifier_state,
                &mut verifier_sum,
                &mut verifier_covector,
                &folding_randomness,
                &source_commitment,
            )
            .unwrap();
        verifier_state.check_eof().unwrap();
        assert_eq!(witness.message.to_slice(), folded_message);
        assert_eq!(covector, verifier_covector);
    }

    fn test_ior_identity_config<F: Field + Codec>(seed: u64, config: &Config<'_, Identity<F>>)
    where
        Standard: Distribution<F>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let f_full: Vec<F> = random_vector(&mut rng, config.source.vector_size());

        let mut covector: Vec<F> = random_vector(&mut rng, config.source.message_length());
        covector.resize(config.covector_length(), F::ZERO);
        let mut verifier_covector = Buffer::from(covector.clone());

        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut prover_state = ProverState::new_std(&ds);
        let f_full_buffer = Buffer::from(f_full.as_slice());
        let source_witness = config.source.commit(&mut prover_state, &[&f_full_buffer]);

        let folding_randomness = sample_folding_randomness(config, &mut rng);
        let folded_message =
            fold_chunks(&f_full, config.source.message_length(), &folding_randomness);

        // h is the post-fold polynomial whose inner product with covector
        // should equal the verifier sum.
        let h: Vec<F> = folded_message.clone();
        let initial_mu = dot(&h, &covector);
        let mut prover_sum = initial_mu;
        let folded_message = Buffer::from(folded_message);
        let mut covector = Buffer::from(covector);

        let _witness = config.prove(
            &mut prover_state,
            folded_message,
            config.source,
            vec![source_witness],
            Claim {
                covector: &mut covector,
                sum: &mut prover_sum,
            },
            &folding_randomness,
        );
        let proof = prover_state.proof();

        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let source_commitment = config
            .source
            .receive_commitment(&mut verifier_state)
            .unwrap();
        let mut verifier_sum = initial_mu;
        let _ = config
            .verify(
                &mut verifier_state,
                &mut verifier_sum,
                &mut verifier_covector,
                &folding_randomness,
                &source_commitment,
            )
            .unwrap();
        verifier_state.check_eof().unwrap();

        assert_eq!(covector, verifier_covector);
        assert_eq!(dot(&h, verifier_covector.to_slice()), verifier_sum);
    }

    fn test_tampered_ood_config<F: Field + Codec>(seed: u64, config: &Config<'_, Identity<F>>)
    where
        Standard: Distribution<F>,
    {
        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut rng = StdRng::seed_from_u64(seed);
        let f_full: Vec<F> = random_vector(&mut rng, config.source.vector_size());

        let mut covector: Vec<F> = random_vector(&mut rng, config.source.message_length());
        covector.resize(config.covector_length(), F::ZERO);
        let mut verifier_covector = Buffer::from(covector.clone());

        // Commit honest f_full, fold to get the honest post-fold message.
        let mut prover_state = ProverState::new_std(&ds);
        let f_full_buffer = Buffer::from(f_full.as_slice());
        let source_witness = config.source.commit(&mut prover_state, &[&f_full_buffer]);
        let folding_randomness = sample_folding_randomness(config, &mut rng);
        let folded_message =
            fold_chunks(&f_full, config.source.message_length(), &folding_randomness);

        let initial_mu = dot(&folded_message, &covector);
        let mut prover_sum = initial_mu;

        // Tamper the post-fold message before proving.
        let mut tampered = folded_message.clone();
        tampered[0] += F::ONE;
        let tampered = Buffer::from(tampered);
        let mut covector = Buffer::from(covector);
        let _witness = config.prove(
            &mut prover_state,
            tampered,
            config.source,
            vec![source_witness],
            Claim {
                covector: &mut covector,
                sum: &mut prover_sum,
            },
            &folding_randomness,
        );
        let proof = prover_state.proof();

        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let source_commitment = config
            .source
            .receive_commitment(&mut verifier_state)
            .unwrap();
        let mut verifier_sum = initial_mu;
        let _ = config
            .verify(
                &mut verifier_state,
                &mut verifier_sum,
                &mut verifier_covector,
                &folding_randomness,
                &source_commitment,
            )
            .unwrap();
        verifier_state.check_eof().unwrap();

        // Sum diverges — downstream sumcheck would reject
        assert_ne!(
            dot(&folded_message, verifier_covector.to_slice()),
            verifier_sum
        );
    }

    fn test<F: Field + Codec + 'static>()
    where
        Standard: Distribution<F>,
    {
        crate::test_utils::init();
        let configs = TestConfig::arbitrary(Identity::<F>::new());
        proptest!(|(seed: u64, config in configs)| {
            test_config(seed, &config.view());
        });
    }

    #[test]
    fn test_field64() {
        test::<fields::Field64>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_2() {
        test::<fields::Field64_2>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_3() {
        test::<fields::Field64_3>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field128() {
        test::<fields::Field128>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field192() {
        test::<fields::Field192>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field256() {
        test::<fields::Field256>();
    }

    #[cfg(debug_assertions)]
    #[test]
    fn mismatched_source_parameters_panic_before_transcript_reads() {
        let params = IrsParams {
            security_target: 128.0,
            decoding_regime: DecodingRegime::Johnson,
            hash_id: BLAKE3,
            num_vectors: 1,
            vector_size: 32,
            interleaving_depth: 4,
            rate: 0.25,
            mode: IrsMode::Standard,
        };
        let source = IrsConfig::<Identity<Field64>>::new(params.clone());
        let target = IrsConfig::new(IrsParams {
            vector_size: source.message_length(),
            interleaving_depth: 1,
            ..params.clone()
        });
        let config = Config::new(&source, &target, 1, PowConfig::none());
        for (rate, fewer_queries) in [(0.125, false), (0.25, true)] {
            let mut committed_source = IrsConfig::new(IrsParams {
                rate,
                ..params.clone()
            });
            committed_source.set_in_domain_samples_for_test(
                config.source.in_domain_samples() - usize::from(fewer_queries),
            );
            let panic = catch_unwind(|| {
                let ds = DomainSeparator::protocol(&config).instance(&Empty);
                let proof = ProverState::new_std(&ds).proof();
                let mut verifier = VerifierState::new_std(&ds, &proof);
                let mut sum = Field64::ZERO;
                let _ = config.verify_for_implicit(
                    &mut verifier,
                    &mut sum,
                    &[Field64::ZERO; 2],
                    &committed_source,
                    &[&IrsCommitment::default()],
                );
            })
            .expect_err("mismatched source parameters must panic in debug builds");
            let message = panic.downcast_ref::<String>().unwrap();
            assert!(message
                .contains("committed source polynomial and query parameters must match source"));
        }
    }

    #[test]
    fn test_ior_identity() {
        crate::test_utils::init();
        let configs = TestConfig::arbitrary(Identity::<fields::Field64>::new());
        proptest!(|(seed: u64, config in configs)| {
            prop_assume!(config.source.in_domain_samples() > 0);
            test_ior_identity_config(seed, &config.view());
        });
    }

    #[test]
    fn test_tampered_ood() {
        crate::test_utils::init();
        let configs = TestConfig::arbitrary(Identity::<fields::Field64>::new());
        proptest!(|(seed: u64, config in configs)| {
            test_tampered_ood_config(seed, &config.view());
        });
    }
}

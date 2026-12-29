//! End-to-end prove/verify roundtrips and rejection tests for the WHIR protocol.

use ark_ff::{AdditiveGroup, Field};
use ark_std::rand::{rngs::StdRng, SeedableRng};

use super::{params::ProtocolConfig, ProverClaim};
use crate::{
    algebra::{
        embedding::{Basefield, Embedding, Identity},
        fields::{Field256, Field64_2},
        linear_form::{Covector, Evaluate, LinearForm, MultilinearExtension},
        random_vector,
    },
    buffer::{Buffer, BufferMath, BufferOps},
    decoding::DecodingRegime,
    hash,
    transcript::{codecs::Empty, DomainSeparator, ProverState, VerifierMessage, VerifierState},
    whir::params::{Mode, Params, RateSchedule},
};

// ── Small-test field and config (Field64_2, λ=40, fast) ─────────────────

type SmallF = Field64_2;
type SmallEmbed = Identity<SmallF>;

fn small_params(mode: Mode, size: usize) -> Params {
    Params {
        mode,
        regime: DecodingRegime::Johnson,
        bits: 40,
        pow: 10,
        hash: hash::BLAKE3,
        size,
        rate: 1,
        folds: [2, 2],
        schedule: RateSchedule::Stepping,
    }
}

// ── Test helpers ─────────────────────────────────────────────────────────

/// A shared `&'static Empty` so that the returned `DomainSeparator` carries
/// a `'static` lifetime (required by `VerifierState::new_std`).
static EMPTY: Empty = Empty;

/// Construct a deterministic `DomainSeparator` for the given label.
fn make_ds(label: &str) -> DomainSeparator<'static, Empty> {
    DomainSeparator::protocol(&"whir-test")
        .session(&label.to_string())
        .instance(&EMPTY)
}

struct Proven {
    proof: crate::transcript::Proof,
    ds: DomainSeparator<'static, Empty>,
    forms: Vec<MultilinearExtension<SmallF>>,
    values: Vec<SmallF>,
    prover_claim: ProverClaim<SmallF>,
}

/// Build a witness, compute its evaluations, and prove them.
fn build_and_prove(
    config: &ProtocolConfig<SmallEmbed>,
    num_claims: usize,
    seed: u64,
    label: &str,
) -> Proven {
    let embedding = <SmallEmbed as Default>::default();
    let mut rng = StdRng::seed_from_u64(seed);
    let witness = Buffer::<SmallF>::random(&mut rng, config.params().size);
    let mu = config.params().size.trailing_zeros() as usize;

    let forms: Vec<MultilinearExtension<SmallF>> = (0..num_claims)
        .map(|_| MultilinearExtension {
            point: random_vector::<SmallF>(&mut rng, mu),
        })
        .collect();
    let values: Vec<SmallF> = forms
        .iter()
        .map(|f| f.evaluate(&embedding, witness.to_slice()))
        .collect();
    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();

    let ds = make_ds(label);
    let mut ps = ProverState::new_std(&ds);
    let committed = config.commit(&mut ps, witness);
    let prover_claim = config.prove(&mut ps, committed, &form_refs, &values);
    let proof = ps.proof();

    Proven {
        proof,
        ds,
        forms,
        values,
        prover_claim,
    }
}

/// Run a full roundtrip: commit → prove → verify.
/// Panics if anything fails.
fn full_roundtrip(config: &ProtocolConfig<SmallEmbed>, num_claims: usize, seed: u64, label: &str) {
    let Proven {
        proof,
        ds,
        forms,
        values,
        ..
    } = build_and_prove(config, num_claims, seed, label);
    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();

    let config = ProtocolConfig::<SmallEmbed>::try_new(config.params(), config.layout()).unwrap();
    let mut vs = VerifierState::new_std(&ds, &proof);
    let commitment = config.receive_commitment(&mut vs).unwrap();
    config
        .verify(&mut vs, commitment, &form_refs, &values)
        .unwrap();
    vs.check_eof().unwrap();
}

// ── Base-field embedding (witness over base prime field, claims over ext) ──

/// `Basefield<Field64_2>`: base prime field `Field64` → degree-2 extension.
/// Exercises round 0's base→ext code-switch end to end.
type MixedField = Field64_2;
type MixedEmbed = Basefield<MixedField>;
type MixedSource = <MixedEmbed as Embedding>::Source;

/// `full_roundtrip` with the witness over `M::Source` (base) and forms/values
/// over `M::Target` (ext).
fn full_roundtrip_mixed(
    config: &ProtocolConfig<MixedEmbed>,
    num_claims: usize,
    seed: u64,
    label: &str,
) {
    let embedding = <MixedEmbed as Default>::default();
    let mut rng = StdRng::seed_from_u64(seed);
    let witness = Buffer::<MixedSource>::random(&mut rng, config.params().size);
    let mu = config.params().size.trailing_zeros() as usize;

    let forms: Vec<MultilinearExtension<MixedField>> = (0..num_claims)
        .map(|_| MultilinearExtension {
            point: random_vector::<MixedField>(&mut rng, mu),
        })
        .collect();
    let values: Vec<MixedField> = forms
        .iter()
        .map(|f| f.evaluate(&embedding, witness.to_slice()))
        .collect();
    let form_refs: Vec<&dyn LinearForm<MixedField>> = forms
        .iter()
        .map(|f| f as &dyn LinearForm<MixedField>)
        .collect();

    let ds = make_ds(label);
    let mut ps = ProverState::new_std(&ds);
    let committed = config.commit(&mut ps, witness);
    config.prove(&mut ps, committed, &form_refs, &values);
    let proof = ps.proof();

    let mut vs = VerifierState::new_std(&ds, &proof);
    let commitment = config.receive_commitment(&mut vs).unwrap();
    config
        .verify(&mut vs, commitment, &form_refs, &values)
        .unwrap();
    vs.check_eof().unwrap();
}

/// Expect verification to fail (handles both `verifier_panics` and normal builds).
fn assert_verify_rejected(verify: impl FnOnce() -> crate::transcript::VerificationResult<()>) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(verify));
    match result {
        Err(_) | Ok(Err(_)) => {} // panicked or returned Err — failure as expected
        Ok(Ok(())) => panic!("expected verification to fail but it succeeded"),
    }
}

// ── Positive tests: happy paths ──────────────────────────────────────────

#[test]
fn roundtrip_zk_with_rounds() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    assert!(config.has_rounds(), "expected at least one round");
    full_roundtrip(&config, 1, 0, "roundtrip_zk_with_rounds");
}

#[test]
fn roundtrip_standard_with_rounds() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    assert!(config.has_rounds(), "expected at least one round");
    full_roundtrip(&config, 1, 1, "roundtrip_standard_with_rounds");
}

#[test]
fn roundtrip_standard_with_rounds_basefield() {
    let config =
        ProtocolConfig::<MixedEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    assert!(config.has_rounds(), "expected at least one round");
    full_roundtrip_mixed(&config, 1, 10, "roundtrip_standard_with_rounds_basefield");
}

#[test]
fn roundtrip_zk_with_rounds_basefield() {
    let config =
        ProtocolConfig::<MixedEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    assert!(config.has_rounds(), "expected at least one round");
    full_roundtrip_mixed(&config, 3, 11, "roundtrip_zk_with_rounds_basefield");
}

#[test]
fn roundtrip_zk_basecase_only() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 3)).unwrap();
    assert!(!config.has_rounds(), "expected basecase-only plan");
    full_roundtrip(&config, 1, 2, "roundtrip_zk_basecase_only");
}

#[test]
fn roundtrip_standard_basecase_only() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 3)).unwrap();
    assert!(!config.has_rounds(), "expected basecase-only plan");
    full_roundtrip(&config, 1, 3, "roundtrip_standard_basecase_only");
}

#[test]
fn roundtrip_standard_zero_witness() {
    // A zero witness folds to a zero final vector, so its evaluation at the
    // final point is zero and the final opening must not divide by it.
    for size in [1 << 3, 1 << 12] {
        let config =
            ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, size)).unwrap();
        let mut rng = StdRng::seed_from_u64(20);
        let form = MultilinearExtension {
            point: random_vector::<SmallF>(&mut rng, size.trailing_zeros() as usize),
        };
        let forms: [&dyn LinearForm<SmallF>; 1] = [&form];
        let values = [SmallF::ZERO];

        let ds = make_ds("roundtrip_standard_zero_witness");
        let mut ps = ProverState::new_std(&ds);
        let committed = config.commit(&mut ps, Buffer::from(vec![SmallF::ZERO; size]));
        config.prove(&mut ps, committed, &forms, &values);
        let proof = ps.proof();

        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs).unwrap();
        config.verify(&mut vs, commitment, &forms, &values).unwrap();
        vs.check_eof().unwrap();

        // The proof for a zero witness does not verify a non-zero claim.
        let false_values = [SmallF::ONE];
        assert_verify_rejected(|| {
            let mut vs = VerifierState::new_std(&ds, &proof);
            let commitment = config.receive_commitment(&mut vs)?;
            config.verify(&mut vs, commitment, &forms, &false_values)?;
            vs.check_eof()
        });
    }
}

#[test]
fn roundtrip_multiple_claims_zk() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    full_roundtrip(&config, 4, 4, "roundtrip_multiple_claims_zk");
}

#[test]
fn roundtrip_multiple_claims_standard() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    full_roundtrip(&config, 4, 5, "roundtrip_multiple_claims_standard");
}

/// Standard mode accepts every decoding regime and fold layout, including
/// Unique's fixed single OOD sample and folding factor 1.
#[test]
fn roundtrip_standard_all_regimes_and_folds() {
    for (i, regime) in [
        DecodingRegime::Unique,
        DecodingRegime::Johnson,
        DecodingRegime::Capacity,
    ]
    .into_iter()
    .enumerate()
    {
        for (j, folds) in [[1, 1], [2, 3]].into_iter().enumerate() {
            let config = ProtocolConfig::<SmallEmbed>::derive(Params {
                regime,
                folds,
                ..small_params(Mode::Standard, 1 << 12)
            })
            .unwrap();
            assert!(config.has_rounds(), "expected at least one round");
            let label = format!("roundtrip_standard_{regime}_{folds:?}");
            full_roundtrip(&config, 2, 20 + (2 * i + j) as u64, &label);
        }
    }
}

// ── Negative tests: input validation ─────────────────────────────────────

#[test]
#[should_panic(expected = "linear_forms.len() != evaluations.len()")]
fn prove_rejects_form_evaluation_count_mismatch() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    let mut rng = StdRng::seed_from_u64(0);
    let witness = Buffer::<SmallF>::random(&mut rng, config.params().size);
    let mu = config.params().size.trailing_zeros() as usize;
    let form: MultilinearExtension<SmallF> = MultilinearExtension {
        point: random_vector(&mut rng, mu),
    };
    let ds = DomainSeparator::protocol(&"whir-test")
        .session(&"count-mismatch".to_string())
        .instance(&Empty);
    let mut ps = ProverState::new_std(&ds);
    let committed = config.commit(&mut ps, witness);
    // 1 form but 2 values — should panic
    config.prove(
        &mut ps,
        committed,
        &[&form as &dyn LinearForm<SmallF>],
        &[SmallF::from(1u64), SmallF::from(2u64)],
    );
}

#[test]
#[should_panic(expected = "whir requires ≥ 1")]
fn prove_rejects_empty_forms() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    let mut rng = StdRng::seed_from_u64(0);
    let witness = Buffer::<SmallF>::random(&mut rng, config.params().size);
    let ds = DomainSeparator::protocol(&"whir-test")
        .session(&"empty-forms".to_string())
        .instance(&Empty);
    let mut ps = ProverState::new_std(&ds);
    let committed = config.commit(&mut ps, witness);
    // No forms at all — should panic
    config.prove(&mut ps, committed, &[], &[]);
}

// ── Negative tests: wrong claimed values ──────────────────────────────────

#[test]
fn verify_rejects_wrong_evaluation_zk() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    let Proven {
        proof,
        ds,
        forms,
        values: true_values,
        ..
    } = build_and_prove(&config, 1, 10, "verify_rejects_wrong_evaluation_zk");

    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();
    // Shift the claimed value by 1 — the proof is now inconsistent with this claim
    let wrong_values = vec![true_values[0] + SmallF::from(1u64)];

    assert_verify_rejected(|| {
        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs)?;
        config.verify(&mut vs, commitment, &form_refs, &wrong_values)?;
        vs.check_eof()
    });
}

#[test]
fn verify_rejects_wrong_evaluation_standard() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    let Proven {
        proof,
        ds,
        forms,
        values: true_values,
        ..
    } = build_and_prove(&config, 1, 11, "verify_rejects_wrong_evaluation_standard");

    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();
    let wrong_values = vec![true_values[0] + SmallF::from(1u64)];

    assert_verify_rejected(|| {
        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs)?;
        config.verify(&mut vs, commitment, &form_refs, &wrong_values)?;
        vs.check_eof()
    });
}

#[test]
fn verify_rejects_wrong_evaluation_multiple_claims() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    let Proven {
        proof,
        ds,
        forms,
        mut values,
        ..
    } = build_and_prove(
        &config,
        3,
        12,
        "verify_rejects_wrong_evaluation_multiple_claims",
    );

    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();
    // Corrupt the second claim
    values[1] += SmallF::from(42u64);

    assert_verify_rejected(|| {
        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs)?;
        config.verify(&mut vs, commitment, &form_refs, &values)?;
        vs.check_eof()
    });
}

/// The evaluations must be bound before the RLC challenge `ρ`. Otherwise a
/// prover who knows `ρ` shifts the first value by `δ` and the second by `-δ/ρ`,
/// which leaves `v₀ + ρ·v₁` unchanged.
#[test]
fn verify_rejects_false_evaluations_with_the_same_combination() {
    for mode in [Mode::Standard, Mode::ZeroKnowledge] {
        let config = ProtocolConfig::<SmallEmbed>::derive(small_params(mode, 1 << 12)).unwrap();
        let Proven {
            proof,
            ds,
            forms,
            mut values,
            prover_claim,
        } = build_and_prove(&config, 2, 13, "verify_rejects_same_combination");

        let form_refs: Vec<&dyn LinearForm<SmallF>> =
            forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();
        let rho = prover_claim.rlc_coefficients[1];
        let delta = SmallF::from(42u64);
        values[0] += delta;
        values[1] -= delta / rho;

        assert_verify_rejected(|| {
            let mut vs = VerifierState::new_std(&ds, &proof);
            let commitment = config.receive_commitment(&mut vs)?;
            config.verify(&mut vs, commitment, &form_refs, &values)?;
            vs.check_eof()
        });
    }
}

/// The forms must be bound before the RLC challenge `ρ`. Two statements with
/// the same values but different forms must get different challenges.
#[test]
fn rlc_challenge_depends_on_the_forms() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 1 << 12)).unwrap();
    let embedding = <SmallEmbed as Default>::default();
    let size = config.params().size;
    let witness = || Buffer::<SmallF>::random(&mut StdRng::seed_from_u64(17), size);
    let w = witness();
    let w = w.to_slice();

    let mut rng = StdRng::seed_from_u64(18);
    let mu = size.trailing_zeros() as usize;
    let first = MultilinearExtension::new(random_vector::<SmallF>(&mut rng, mu));
    let second = MultilinearExtension::new(random_vector::<SmallF>(&mut rng, mu));

    // A different linear function with the same value on the witness.
    let mut weights = vec![SmallF::ZERO; size];
    first.accumulate(&mut weights, SmallF::ONE);
    weights[0] += w[1];
    weights[1] -= w[0];
    let other = Covector::new(weights);
    let values = [
        first.evaluate(&embedding, w),
        second.evaluate(&embedding, w),
    ];
    assert_eq!(other.evaluate(&embedding, w), values[0]);

    let challenges = |form: &dyn LinearForm<SmallF>| {
        let ds = make_ds("rlc_challenge_depends_on_the_forms");
        let mut ps = ProverState::new_std(&ds);
        let committed = config.commit(&mut ps, witness());
        config
            .prove(&mut ps, committed, &[form, &second], &values)
            .rlc_coefficients
    };
    assert_eq!(challenges(&first), challenges(&first));
    assert_ne!(challenges(&first), challenges(&other));
}

#[test]
fn verify_rejects_wrong_form() {
    // Correct proof and values, but verify is called with a different form.
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    let Proven {
        proof, ds, values, ..
    } = build_and_prove(&config, 1, 20, "verify_rejects_wrong_form");

    // Construct a different form at a different evaluation point
    let mut rng = StdRng::seed_from_u64(999);
    let mu = config.params().size.trailing_zeros() as usize;
    let wrong_form: MultilinearExtension<SmallF> = MultilinearExtension {
        point: random_vector(&mut rng, mu),
    };

    assert_verify_rejected(|| {
        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs)?;
        config.verify(&mut vs, commitment, &[&wrong_form], &values)
    });
}

// ── Negative tests: tampered proof ────────────────────────────────────────

#[test]
fn verify_rejects_tampered_proof() {
    let config =
        ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::ZeroKnowledge, 1 << 12)).unwrap();
    let Proven {
        mut proof,
        ds,
        forms,
        values,
        ..
    } = build_and_prove(&config, 1, 30, "verify_rejects_tampered_proof");

    let form_refs: Vec<&dyn LinearForm<SmallF>> =
        forms.iter().map(|f| f as &dyn LinearForm<SmallF>).collect();

    // Flip a byte in the middle of the transcript to corrupt the proof
    let mid = proof.narg_string.len() / 2;
    proof.narg_string[mid] ^= 0xff;

    assert_verify_rejected(|| {
        let mut vs = VerifierState::new_std(&ds, &proof);
        let commitment = config.receive_commitment(&mut vs)?;
        config.verify(&mut vs, commitment, &form_refs, &values)?;
        vs.check_eof()
    });
}

// ── Large integration tests (Field256, λ=128, realistic) ─────────────────
// These cover the full security target with a 2^19 witness and multiple
// folding rounds. Kept for end-to-end regression coverage.

type LargeF = Field256;
type LargeEmbed = Identity<LargeF>;

fn large_roundtrip(mode: Mode, seed: u64) {
    crate::test_utils::init();
    let config = ProtocolConfig::<LargeEmbed>::derive(Params {
        mode,
        bits: 128,
        hash: hash::SHA2,
        size: 1 << 19,
        rate: 2,
        folds: [3, 3],
        ..small_params(mode, 1 << 19)
    })
    .unwrap();

    let mut rng = StdRng::seed_from_u64(seed);
    let witness = Buffer::<LargeF>::random(&mut rng, config.params().size);
    let mu = config.params().size.trailing_zeros() as usize;
    let embedding = <LargeEmbed as Default>::default();

    let forms: Vec<MultilinearExtension<LargeF>> = (0..3)
        .map(|_| MultilinearExtension {
            point: random_vector::<LargeF>(&mut rng, mu),
        })
        .collect();
    let values: Vec<LargeF> = forms
        .iter()
        .map(|f| f.evaluate(&embedding, witness.to_slice()))
        .collect();
    let form_refs: Vec<&dyn LinearForm<LargeF>> =
        forms.iter().map(|f| f as &dyn LinearForm<LargeF>).collect();

    let ds = DomainSeparator::protocol(&"whir-large-test")
        .session(&format!("three-claims mode={} seed={seed}", mode.is_zk()))
        .instance(&Empty);

    let mut ps = ProverState::new_std(&ds);
    let committed = config.commit(&mut ps, witness);
    config.prove(&mut ps, committed, &form_refs, &values);
    let proof = ps.proof();

    let mut vs = VerifierState::new_std(&ds, &proof);
    let commitment = config.receive_commitment(&mut vs).unwrap();
    config
        .verify(&mut vs, commitment, &form_refs, &values)
        .unwrap();
    vs.check_eof().unwrap();
}

#[test]
fn roundtrip_2_pow_20_three_claims_zk() {
    large_roundtrip(Mode::ZeroKnowledge, 0);
}

#[test]
fn roundtrip_2_pow_20_three_claims_standard() {
    large_roundtrip(Mode::Standard, 1);
}

#[test]
fn commitment_binds_policy_and_layout_before_the_first_challenge() {
    let params = small_params(Mode::Standard, 4096);
    let ds = make_ds("shared application transcript");
    let challenge = |config: &ProtocolConfig<SmallEmbed>| {
        let mut ps = ProverState::new_std(&ds);
        let _ = config.commit(&mut ps, Buffer::ones(params.size));
        let challenge = ps.verifier_message::<[u8; 32]>();
        (ps.proof().narg_string, challenge)
    };
    let config = ProtocolConfig::<SmallEmbed>::derive(params).unwrap();
    let (root, first) = challenge(&config);
    let mut changed = config.layout().clone();
    changed.final_rate += 1;
    let mut policy = *config.params();
    policy.pow += 1;
    for other in [
        ProtocolConfig::try_new(&policy, config.layout()).unwrap(),
        ProtocolConfig::try_new(config.params(), &changed).unwrap(),
    ] {
        let (same_root, second) = challenge(&other);
        assert_eq!(root, same_root);
        assert_ne!(first, second);
    }
}

#[test]
fn verifier_rejects_a_config_change_after_receiving_the_commitment() {
    let config = ProtocolConfig::<SmallEmbed>::derive(small_params(Mode::Standard, 4096)).unwrap();
    let Proven {
        proof,
        ds,
        forms,
        values,
        ..
    } = build_and_prove(&config, 1, 1, "policy");
    let mut policy = *config.params();
    policy.pow += 1;
    let other = ProtocolConfig::<SmallEmbed>::try_new(&policy, config.layout()).unwrap();
    let mut vs = VerifierState::new_std(&ds, &proof);
    let commitment = config.receive_commitment(&mut vs).unwrap();
    assert_verify_rejected(|| other.verify(&mut vs, commitment, &[&forms[0]], &values));
}

#[test]
fn adaptive_layout_roundtrips_without_search_preferences() {
    for mode in [Mode::Standard, Mode::ZeroKnowledge] {
        let params = Params {
            schedule: RateSchedule::Adaptive(0.5.into()),
            ..small_params(mode, 4096)
        };
        let (security, _) = params.split();
        let prover = ProtocolConfig::<SmallEmbed>::derive(params).unwrap();
        let mut bytes = Vec::new();
        ciborium::into_writer(prover.layout(), &mut bytes).unwrap();
        let layout = ciborium::from_reader(bytes.as_slice()).unwrap();
        let verifier = ProtocolConfig::<SmallEmbed>::try_new(&security, &layout).unwrap();
        assert_eq!(verifier, prover);
        full_roundtrip(&prover, 1, 13, "adaptive public layout");
    }
}

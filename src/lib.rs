//! WHIR: a Reed–Solomon proximity-based polynomial commitment scheme with
//! standard and zero-knowledge modes.
//!
//! The prover calls [`ProtocolConfig::derive`] and shares [`ProtocolConfig::layout`]
//! separately from the proof. The verifier calls [`ProtocolConfig::try_new`] with
//! its own [`SecurityParams`] and the public [`Layout`]. [`JointOpeningConfig`]
//! opens two separately committed witnesses together.
//!
//! Both commitment paths absorb the versioned protocol identifier before
//! sampling challenges. Proofs and serialized configurations from before
//! public layout binding are incompatible with this version.
//!
//! # Where things live
//!
//! ```text
//! whir/                 the protocol
//!   params/             Params → ProtocolConfig
//!     request.rs        Params, Mode, RateSchedule, ProtocolSpec
//!     derive.rs         ProtocolConfig::derive, per-round construction
//!     security.rs       per-round soundness bits
//!     adaptive_rates.rs RateSchedule::Adaptive planner
//!     masks.rs          ZK mask dimensions
//!     joint_opening.rs  JointOpeningConfig::derive
//!   commit.rs           ProtocolConfig::commit, receive_commitment
//!   prover.rs           ProtocolConfig::prove, ProverClaim
//!   verifier.rs         ProtocolConfig::verify
//!   round.rs            prover/verifier round loop
//!   kernel.rs           verifier's implicit kernel
//!   zk/                 ZK masks: sampling, overlay, binding, claims
//!   joint_opening.rs    joint commit/prove/verify of two witnesses
//! protocols/            sub-protocols, each with its own Config:
//!                       sumcheck, code_switch, basecase, irs_commit,
//!                       matrix_commit, merkle_tree,
//!                       proof_of_work; plus challenge samplers
//! decoding.rs           Reed–Solomon decoding regimes and bounds
//! algebra/              fields, embeddings, linear forms, NTT, vector math
//! buffer/               backend-agnostic vector storage
//! hash/, engines.rs     hash engines and their registry
//! transcript/           Fiat–Shamir transcript (spongefish)
//! bits.rs               security levels and error probabilities in bits
//! type_info.rs          type tags checked on deserialization
//! ark_serde.rs          Serde support for ark_ff types
//! utils.rs              iterator and sizing helpers
//! bin/main.rs           command-line demo
//! ```

pub mod algebra;
pub mod ark_serde;
pub mod bits;
pub mod buffer;
mod decoding;
pub mod engines;
pub mod hash;
pub mod protocols;
pub mod transcript;
pub mod type_info;
pub mod utils; // Utils in general
mod whir;

pub use decoding::DecodingRegime;
pub use whir::{
    params::{
        DeriveError, JointOpeningConfig, KneeWeight, Layout, Mode, Params, ProtocolConfig,
        ProtocolSpec, RateSchedule, RoundLayout, SearchParams, SecurityParams,
    },
    Commitment, CommittedWitness, FirstCommitment, FirstWitness, JointCommitment, JointWitness,
    ProverClaim,
};

#[cfg(test)]
mod test_utils;

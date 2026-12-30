//! User-facing parameter request: mode, decoding regime, security, sizes, and rate schedule.
//! `ProtocolConfig::derive` turns a request into concrete round parameters.

use std::fmt;

use ordered_float::OrderedFloat;
use serde::{
    de::{Error, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};

use crate::{
    algebra::embedding::Embedding, decoding::DecodingRegime, engines::EngineId, type_info::Typed,
};

/// Select standard WHIR or zero-knowledge WHIR with overlaid masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Standard,
    ZeroKnowledge,
}

impl Mode {
    pub const fn is_zk(self) -> bool {
        matches!(self, Self::ZeroKnowledge)
    }
}

/// Security and layout choices. Rates and folds use base-two logarithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Params {
    pub mode: Mode,
    pub regime: DecodingRegime,
    /// Required security bits for each checked protocol step.
    pub bits: u32,
    /// Maximum grinding bits per step; zero-knowledge mode receives no grinding credit.
    pub pow: u32,
    pub hash: EngineId,
    pub size: usize,
    /// Starting log inverse rate for stepping and capped schedules.
    pub rate: u32,
    /// First and later log folding factors for stepping and capped schedules.
    pub folds: [usize; 2],
    pub schedule: RateSchedule,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateSchedule {
    Stepping,
    Capped(u32),
    /// Select the initial and subsequent log inverse rates (1–20) and both
    /// log folding factors (1–8), ignoring the supplied rate and folds.
    /// Minimize the weighted geometric mean of estimated proving time and
    /// expected proof bytes. Zero minimizes size and one minimizes time.
    /// Size-focused choices can require large prover allocations.
    Adaptive(KneeWeight),
}

/// Clamp weights to `[0,1]`; NaN selects equal weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "f64")]
pub struct KneeWeight(pub(super) OrderedFloat<f64>);

impl From<f64> for KneeWeight {
    fn from(value: f64) -> Self {
        Self(OrderedFloat(if value.is_nan() {
            0.5
        } else {
            value.clamp(0.0, 1.0)
        }))
    }
}

impl RateSchedule {
    pub(super) fn step(self, rate: u32, folds: u32) -> u32 {
        let rate = rate.saturating_add(folds.saturating_sub(1));
        match self {
            Self::Capped(cap) => rate.min(cap),
            _ => rate,
        }
    }
}

/// Verifier policy. Obtain this from the application independently of the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecurityParams {
    pub mode: Mode,
    pub regime: DecodingRegime,
    pub bits: u32,
    pub pow: u32,
    pub hash: EngineId,
    pub size: usize,
}

/// Prover preferences. Adaptive search ignores `rate` and `folds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchParams {
    pub rate: u32,
    pub folds: [usize; 2],
    pub schedule: RateSchedule,
}

impl Params {
    pub const fn split(self) -> (SecurityParams, SearchParams) {
        let Self {
            mode,
            regime,
            bits,
            pow,
            hash,
            size,
            rate,
            folds,
            schedule,
        } = self;
        (
            SecurityParams {
                mode,
                regime,
                bits,
                pow,
                hash,
                size,
            },
            SearchParams {
                rate,
                folds,
                schedule,
            },
        )
    }
}

/// One folding block. Both fields are base-two logarithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundLayout {
    /// Log inverse code rate.
    pub rate: u32,
    /// Number of sumcheck rounds before the next commitment.
    pub folds: u32,
}

/// Public input shared by prover and verifier. Sizes follow from the policy and folds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    #[serde(deserialize_with = "deserialize_rounds")]
    pub rounds: Vec<RoundLayout>,
    /// Log inverse rate of the unfolded terminal commitment.
    pub final_rate: u32,
}

// Each block consumes at least one dimension. Bound allocation even for a
// sequence with no length prefix or an untrusted size hint.
fn deserialize_rounds<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<RoundLayout>, D::Error> {
    struct Rounds;
    impl<'de> Visitor<'de> for Rounds {
        type Value = Vec<RoundLayout>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded sequence of WHIR folding blocks")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut rounds = Vec::new();
            while let Some(round) = seq.next_element()? {
                if rounds.len() >= usize::BITS as usize - 1 {
                    return Err(A::Error::custom("too many folding blocks"));
                }
                rounds.push(round);
            }
            Ok(rounds)
        }
    }
    de.deserialize_seq(Rounds)
}

/// Serializable inputs for a trusted configuration. For an untrusted layout,
/// use [`super::ProtocolConfig::try_new`] with the verifier's own policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct ProtocolSpec<M: Embedding> {
    pub embedding: Typed<M>,
    pub params: SecurityParams,
    pub layout: Layout,
}

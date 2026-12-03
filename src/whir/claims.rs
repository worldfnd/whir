//! The opening claims the transcript binds before the RLC challenge.

use ark_ff::Field;

use crate::{
    algebra::linear_form::{encode_vector, LinearForm},
    transcript::{codecs::U64, Encoding},
};

/// The linear forms and claimed evaluations of an opening, absorbed as one
/// public message.
///
/// Layout: `U64(#forms) ‖ (U64(len) ‖ form)* ‖ U64(#evaluations) ‖ evaluations`.
pub(super) struct Claims<'a, F: Field> {
    pub forms: &'a [&'a dyn LinearForm<F>],
    pub evaluations: &'a [F],
}

impl<F: Field + Encoding> Encoding for Claims<'_, F> {
    type Encoded = Vec<u8>;

    fn encode(&self) -> Self::Encoded {
        let forms: Vec<_> = self.forms.iter().map(|form| form.encode()).collect();
        let size = 8 * (2 + forms.len())
            + forms.iter().map(Vec::len).sum::<usize>()
            + self.evaluations.first().map_or(0, F::compressed_size) * self.evaluations.len();
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&U64(forms.len() as u64).encode());
        for form in &forms {
            out.extend_from_slice(&U64(form.len() as u64).encode());
            out.extend_from_slice(form);
        }
        encode_vector(&mut out, self.evaluations);
        out
    }
}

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

impl<F: Field + Encoding> Claims<'_, F> {
    /// Stream the encoded claims directly into `absorb` one form at a time,
    /// avoiding assembling all encoded forms into a second flat buffer.
    pub(super) fn absorb(&self, absorb: &mut dyn FnMut(&[u8])) {
        absorb(&U64(self.forms.len() as u64).encode());
        for form in self.forms {
            let encoded = form.encode();
            absorb(&U64(encoded.len() as u64).encode());
            absorb(&encoded);
        }
        let mut evaluations = Vec::new();
        encode_vector(&mut evaluations, self.evaluations);
        absorb(&evaluations);
    }
}

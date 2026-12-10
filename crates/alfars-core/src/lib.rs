//! L0a pure platform-agnostic foundation crate for `alfa.rs`.
//!
//! Holds zero-OS-dependency primitives: temporal/calendar types (`time`),
//! bounded JSON/canonical-JSON/binary-wire codecs (`codec`), scalar/digest IDs
//! (`ids`), and runtime build provenance (`provenance`). Pure financial domain
//! contracts live in L0b `alfars-contracts`, and OS filesystem durability
//! primitives live in L1 `alfars-persistence`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

pub mod codec;
pub mod ids;
pub mod provenance;
pub mod time;

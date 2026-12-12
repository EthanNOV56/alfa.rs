//! Declarative single-sleeve optimization specs (`BookSpec`) and results (`OptResult`).

mod book_spec;
mod opt_result;
mod parse;

pub(crate) use book_spec::PyBookSpec;
pub(crate) use opt_result::PyOptResult;

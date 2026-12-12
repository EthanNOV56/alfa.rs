//! CR-165 / Opt A-25: exact retired TuShare L2 code joins reviewed against
//! the published historical Shenwan taxonomy. No prefix/name inference.
use std::collections::BTreeSet;

pub const REVISION: &str = "SW2014-retired-L2-index-member-inclusive-v2";
pub use crate::storage::sources::tushare::state::RETIRED_SW2014_L2_CODES as RETIRED_L2_CODES;

pub fn extend_codes(codes: &mut BTreeSet<String>) {
    codes.extend(RETIRED_L2_CODES.into_iter().map(str::to_owned));
}

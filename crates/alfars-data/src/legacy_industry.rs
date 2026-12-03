//! CR-165 / Opt A-25: exact retired TuShare L2 code joins reviewed against
//! the published historical Shenwan taxonomy. No prefix/name inference.
use std::collections::BTreeSet;

pub(super) const REVISION: &str = "SW2014-retired-L2-index-member-inclusive-v2";
pub(super) const RETIRED_L2_CODES: [&str; 11] = [
    "801031.SI",
    "801052.SI",
    "801061.SI",
    "801062.SI",
    "801071.SI",
    "801091.SI",
    "801121.SI",
    "801122.SI",
    "801201.SI",
    "801221.SI",
    "801224.SI",
];

pub(super) fn extend_codes(codes: &mut BTreeSet<String>) {
    codes.extend(RETIRED_L2_CODES.into_iter().map(str::to_owned));
}

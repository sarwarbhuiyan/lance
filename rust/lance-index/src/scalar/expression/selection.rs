// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Choose which scalar index searches of a filter to run.
//!
//! A search pays off when it narrows the rows a scan must read. A condition
//! that matches most rows costs a large index search and saves little, while
//! checking it on the rows the other conditions select costs almost nothing.
//! [`ScalarIndexUsage::Auto`] estimates the share of rows each top-level
//! condition of the index search matches and moves the broad ones to the
//! refine expression:
//!
//! - AND: each condition is kept or moved on its own estimate. Kept
//!   conditions are searched most selective first. When every condition is
//!   broad, no index is searched.
//! - OR: an OR is searched only when every branch has an index, and then only
//!   when the sum of the branch estimates is below the threshold.
//! - NOT x: the estimate is `1 - s(x) - nulls(x)`, the rows where `x` is
//!   FALSE.
//!
//! A condition without an estimate keeps its index; a condition whose
//! threshold is 1 is not estimated at all. Moving a condition never changes
//! results: the refine expression checks it on every candidate row.

use std::fmt;
use std::str::FromStr;

use lance_core::{Error, Result};

use super::{IndexInformationProvider, IndexedExpression, ScalarIndexExpr};
use crate::scalar::MatchingRowsEstimate;

/// How a filter planner uses the scalar indices that can answer parts of a
/// filter.
///
/// ```
/// use lance_index::scalar::expression::{ScalarIndexUsage, SelectivityThresholds};
///
/// assert_eq!("always".parse::<ScalarIndexUsage>()?, ScalarIndexUsage::Always);
/// let usage = ScalarIndexUsage::Auto(SelectivityThresholds {
///     btree: 0.05,
///     ..Default::default()
/// });
/// usage.validate()?;
/// assert!("sometimes".parse::<ScalarIndexUsage>().is_err());
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ScalarIndexUsage {
    /// Search every index that can answer a condition, however many rows the
    /// condition matches.
    #[default]
    Always,
    /// Estimate the share of rows each condition matches, and check a
    /// condition above its threshold on candidate rows instead of searching
    /// its index. See the module docs for the rules.
    Auto(SelectivityThresholds),
}

impl ScalarIndexUsage {
    /// [`Self::Auto`] with the default thresholds.
    pub fn auto() -> Self {
        Self::Auto(SelectivityThresholds::default())
    }

    /// Reject thresholds that are not shares of rows between 0 and 1.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Always => Ok(()),
            Self::Auto(thresholds) => thresholds.validate(),
        }
    }
}

impl FromStr for ScalarIndexUsage {
    type Err = Error;

    /// Parse `always` or `auto` (with the default thresholds).
    fn from_str(value: &str) -> Result<Self> {
        if value.eq_ignore_ascii_case("always") {
            Ok(Self::Always)
        } else if value.eq_ignore_ascii_case("auto") {
            Ok(Self::auto())
        } else {
            Err(Error::invalid_input(format!(
                "unknown scalar_index_usage '{value}', expected always or auto"
            )))
        }
    }
}

/// The share of an index's rows above which [`ScalarIndexUsage::Auto`]
/// checks a condition on candidate rows instead of searching the index.
///
/// Each threshold is a share of rows from 0 to 1. A condition whose estimate
/// is above it is checked on candidate rows; 1 always searches the index.
///
/// The defaults come from a benchmark of filtered reads on a 10M-row table
/// (the `scalar_index_usage` bench of the `lance` crate). A B-tree range
/// stopped paying off at about 25% of rows. A bitmap's cost follows the number
/// of postings it reads rather than the share of rows: with 1,000 keys the
/// index beat a scan even at 90% of rows, while with 100,000 keys it lost from
/// about 5%. No bitmap threshold suits both, so by default a bitmap condition
/// is always searched; lower `bitmap` for columns with many keys.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectivityThresholds {
    /// Threshold for B-tree indices.
    pub btree: f64,
    /// Threshold for bitmap indices.
    pub bitmap: f64,
    /// Threshold for any other index type that can estimate its matches.
    pub other: f64,
}

impl Default for SelectivityThresholds {
    fn default() -> Self {
        Self {
            btree: 0.2,
            bitmap: 1.0,
            other: 0.2,
        }
    }
}

impl SelectivityThresholds {
    fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("btree", self.btree),
            ("bitmap", self.bitmap),
            ("other", self.other),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::invalid_input(format!(
                    "selectivity threshold '{name}' must be a share of rows from 0 to 1, got {value}"
                )));
            }
        }
        Ok(())
    }

    /// The threshold for an index of `index_type`, as named by
    /// [`ScalarIndexSearch::index_type`](super::ScalarIndexSearch::index_type).
    pub fn for_index_type(&self, index_type: &str) -> f64 {
        if index_type.eq_ignore_ascii_case("btree") {
            self.btree
        } else if index_type.eq_ignore_ascii_case("bitmap") {
            self.bitmap
        } else {
            self.other
        }
    }
}

/// The estimated share of an index's rows that a search matches, from 0 to 1.
///
/// ```
/// use lance_index::scalar::MatchingRowsEstimate;
/// use lance_index::scalar::expression::SelectivityEstimate;
///
/// let rows = MatchingRowsEstimate::new(100, 300, 50)?;
/// let estimate = SelectivityEstimate::from_rows(&rows, 1_000).unwrap();
/// assert_eq!((estimate.lower, estimate.upper, estimate.null), (0.1, 0.3, 0.05));
/// // Shares are capped at 1 when an index holds rows the table no longer has.
/// let estimate = SelectivityEstimate::from_rows(&rows, 200).unwrap();
/// assert_eq!(estimate.upper, 1.0);
/// assert!(SelectivityEstimate::from_rows(&rows, 0).is_none());
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectivityEstimate {
    /// The smallest share of rows for which the search's condition is TRUE.
    pub lower: f64,
    /// The largest share of rows for which the search's condition is TRUE.
    pub upper: f64,
    /// The share of rows for which the condition is NULL.
    pub null: f64,
}

impl SelectivityEstimate {
    /// Convert row counts into shares of `total_rows`, the rows the index
    /// covers. Returns `None` when `total_rows` is zero.
    pub fn from_rows(estimate: &MatchingRowsEstimate, total_rows: u64) -> Option<Self> {
        if total_rows == 0 {
            return None;
        }
        let share = |rows: u64| (rows as f64 / total_rows as f64).min(1.0);
        Some(Self {
            lower: share(estimate.lower),
            upper: share(estimate.upper),
            null: share(estimate.null_rows),
        })
    }

    /// The share halfway between the bounds, which the planner compares with
    /// the threshold.
    pub fn midpoint(&self) -> f64 {
        (self.lower + self.upper) / 2.0
    }

    fn not(self) -> Self {
        Self {
            lower: (1.0 - self.upper - self.null).max(0.0),
            upper: (1.0 - self.lower - self.null).max(0.0),
            null: self.null,
        }
    }

    // The branches can overlap, so the sum overstates an OR. It is the
    // conservative side: an OR near the threshold is scanned.
    fn or(self, other: Self) -> Self {
        Self {
            lower: (self.lower + other.lower).min(1.0),
            upper: (self.upper + other.upper).min(1.0),
            null: self.null.max(other.null),
        }
    }

    fn and(self, other: Self) -> Self {
        Self {
            lower: (self.lower + other.lower - 1.0).max(0.0),
            upper: self.upper.min(other.upper),
            null: self.null.max(other.null),
        }
    }
}

/// Whether a condition of the index search was searched or checked on rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexDecision {
    /// The condition is answered by its index search.
    Index,
    /// The condition is checked by the refine expression on candidate rows.
    Refine,
}

/// The planner's decision for one top-level condition of a filter's index
/// search under [`ScalarIndexUsage::Auto`], shown in query plans.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexChoice {
    /// The condition's index search, as [`ScalarIndexExpr`] displays it.
    pub search: String,
    /// The estimated share of rows the condition matches, or `None` when an
    /// index on it cannot estimate.
    pub estimate: Option<SelectivityEstimate>,
    /// The threshold the estimate was compared with.
    pub threshold: f64,
    /// What the planner decided.
    pub decision: IndexDecision,
}

impl fmt::Display for IndexChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ", self.search)?;
        match &self.estimate {
            Some(estimate) => write!(
                f,
                "est={:.2}%..{:.2}%",
                estimate.lower * 100.0,
                estimate.upper * 100.0
            )?,
            None => write!(f, "est=none")?,
        }
        let decision = match self.decision {
            IndexDecision::Index => "index",
            IndexDecision::Refine => "refine",
        };
        write!(f, " max={:.2}% -> {decision}", self.threshold * 100.0)
    }
}

/// Keep the selective top-level conditions of `indexed`'s index search and
/// move the broad ones to its refine expression. Returns the decision for
/// each condition, in the order the kept ones are searched.
pub(super) fn select_index_searches(
    indexed: IndexedExpression,
    index_info: &dyn IndexInformationProvider,
    thresholds: &SelectivityThresholds,
) -> (IndexedExpression, Vec<IndexChoice>) {
    let Some(scalar_query) = indexed.scalar_query else {
        return (indexed, Vec::new());
    };
    let mut conjuncts = Vec::new();
    split_and(scalar_query, &mut conjuncts);
    let mut kept = Vec::with_capacity(conjuncts.len());
    let mut moved = Vec::new();
    for conjunct in conjuncts {
        let estimate = estimate(&conjunct, index_info);
        let threshold = threshold(&conjunct, thresholds);
        let choice = IndexChoice {
            search: conjunct.to_string(),
            estimate,
            threshold,
            decision: IndexDecision::Index,
        };
        if estimate.is_some_and(|estimate| estimate.midpoint() > threshold) {
            moved.push((conjunct, choice));
        } else {
            kept.push((conjunct, choice));
        }
    }
    // Most selective first; conditions without an estimate keep their order
    // after the estimated ones.
    kept.sort_by(|(_, a), (_, b)| {
        let key = |choice: &IndexChoice| choice.estimate.map(|estimate| estimate.midpoint());
        match (key(a), key(b)) {
            (Some(a), Some(b)) => a.total_cmp(&b),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
    });
    let mut refine_expr = indexed.refine_expr;
    let mut choices = Vec::with_capacity(kept.len() + moved.len());
    for (conjunct, mut choice) in moved {
        let expr = conjunct.to_expr();
        refine_expr = Some(match refine_expr {
            Some(refine) => refine.and(expr),
            None => expr,
        });
        choice.decision = IndexDecision::Refine;
        choices.push(choice);
    }
    let (kept, kept_choices): (Vec<_>, Vec<_>) = kept.into_iter().unzip();
    choices.splice(0..0, kept_choices);
    (
        IndexedExpression {
            scalar_query: balanced_and(kept),
            refine_expr,
        },
        choices,
    )
}

fn split_and(expr: ScalarIndexExpr, conjuncts: &mut Vec<ScalarIndexExpr>) {
    match expr {
        ScalarIndexExpr::And(lhs, rhs) => {
            split_and(*lhs, conjuncts);
            split_and(*rhs, conjuncts);
        }
        other => conjuncts.push(other),
    }
}

// A balanced tree keeps the nesting depth of a long AND logarithmic, as the
// filter normalization does, so evaluation stays within its depth limit.
fn balanced_and(mut conjuncts: Vec<ScalarIndexExpr>) -> Option<ScalarIndexExpr> {
    match conjuncts.len() {
        0 => None,
        1 => conjuncts.pop(),
        len => {
            let rhs = conjuncts.split_off(len / 2);
            Some(ScalarIndexExpr::And(
                Box::new(balanced_and(conjuncts)?),
                Box::new(balanced_and(rhs)?),
            ))
        }
    }
}

fn estimate(
    expr: &ScalarIndexExpr,
    index_info: &dyn IndexInformationProvider,
) -> Option<SelectivityEstimate> {
    match expr {
        ScalarIndexExpr::Query(search) => index_info.estimate_selectivity(search),
        ScalarIndexExpr::Not(inner) => Some(estimate(inner, index_info)?.not()),
        ScalarIndexExpr::Or(lhs, rhs) => {
            Some(estimate(lhs, index_info)?.or(estimate(rhs, index_info)?))
        }
        ScalarIndexExpr::And(lhs, rhs) => {
            Some(estimate(lhs, index_info)?.and(estimate(rhs, index_info)?))
        }
    }
}

fn threshold(expr: &ScalarIndexExpr, thresholds: &SelectivityThresholds) -> f64 {
    match expr {
        ScalarIndexExpr::Query(search) => thresholds.for_index_type(&search.index_type),
        ScalarIndexExpr::Not(inner) => threshold(inner, thresholds),
        ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
            threshold(lhs, thresholds).min(threshold(rhs, thresholds))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ops::Bound;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use lance_datafusion::planner::Planner;
    use rstest::rstest;

    use super::*;
    use crate::scalar::SargableQuery;
    use crate::scalar::expression::{
        FilterPlan, MultiQueryParser, SargableQueryParser, ScalarIndexSearch, create_filter_plan,
    };

    /// Each column holds the values 0 to 99 evenly, plus 10% NULLs. Column
    /// `z` has an index that cannot estimate.
    const NULL_SHARE: f64 = 0.1;

    /// Thresholds the cases below are written for, independent of the defaults.
    fn auto() -> ScalarIndexUsage {
        ScalarIndexUsage::Auto(SelectivityThresholds {
            btree: 0.1,
            bitmap: 0.25,
            other: 0.1,
        })
    }

    struct Indices {
        usage: ScalarIndexUsage,
        columns: HashMap<String, (DataType, MultiQueryParser)>,
    }

    impl Indices {
        fn new(usage: ScalarIndexUsage) -> Self {
            let columns = [("x", "BTree"), ("y", "Bitmap"), ("z", "BTree")]
                .into_iter()
                .map(|(column, index_type)| {
                    let parser = SargableQueryParser::new(
                        format!("{column}_idx"),
                        index_type.to_string(),
                        false,
                    );
                    (
                        column.to_string(),
                        (DataType::Int32, MultiQueryParser::single(Box::new(parser))),
                    )
                })
                .collect();
            Self { usage, columns }
        }
    }

    fn value(bound: &ScalarValue) -> Option<f64> {
        match bound {
            ScalarValue::Int32(Some(value)) => Some(f64::from(*value)),
            _ => None,
        }
    }

    impl IndexInformationProvider for Indices {
        fn get_index(&self, col: &str) -> Option<(&DataType, &MultiQueryParser)> {
            self.columns
                .get(col)
                .map(|(data_type, parser)| (data_type, parser))
        }

        fn index_usage(&self) -> ScalarIndexUsage {
            self.usage
        }

        fn estimate_selectivity(&self, search: &ScalarIndexSearch) -> Option<SelectivityEstimate> {
            if search.column == "z" {
                return None;
            }
            let query = search.query.as_any().downcast_ref::<SargableQuery>()?;
            let values_share = 1.0 - NULL_SHARE;
            let (share, null) = match query {
                SargableQuery::Range(lower, upper) => {
                    let lower = match lower {
                        Bound::Unbounded => 0.0,
                        Bound::Included(v) => value(v)?,
                        Bound::Excluded(v) => value(v)? + 1.0,
                    };
                    let upper = match upper {
                        Bound::Unbounded => 100.0,
                        Bound::Included(v) => value(v)? + 1.0,
                        Bound::Excluded(v) => value(v)?,
                    };
                    (
                        (upper - lower).clamp(0.0, 100.0) / 100.0 * values_share,
                        NULL_SHARE,
                    )
                }
                SargableQuery::Equals(_) => (0.01 * values_share, NULL_SHARE),
                SargableQuery::IsIn(values) => {
                    (values.len() as f64 * 0.01 * values_share, NULL_SHARE)
                }
                SargableQuery::IsNull() => (NULL_SHARE, 0.0),
                _ => return None,
            };
            Some(SelectivityEstimate {
                lower: share,
                upper: share,
                null,
            })
        }
    }

    fn plan_filter(filter: &str, usage: ScalarIndexUsage) -> FilterPlan {
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
            Field::new("z", DataType::Int32, true),
        ]));
        let planner = Planner::new(schema);
        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        create_filter_plan(expr, &Indices::new(usage), true).unwrap()
    }

    fn decisions(plan: &FilterPlan) -> Vec<(String, IndexDecision)> {
        plan.index_choices
            .iter()
            .map(|choice| (choice.search.clone(), choice.decision))
            .collect()
    }

    fn index_query(plan: &FilterPlan) -> Option<String> {
        plan.index_query.as_ref().map(|query| query.to_string())
    }

    fn refine(plan: &FilterPlan) -> Option<String> {
        plan.refine_expr.as_ref().map(|expr| expr.to_string())
    }

    #[test]
    fn always_searches_every_index() {
        let plan = plan_filter("x < 50 AND y = 3", ScalarIndexUsage::Always);
        assert!(plan.index_choices.is_empty());
        assert_eq!(
            index_query(&plan).unwrap(),
            "AND([x < 50]@x_idx(BTree),[y = 3]@y_idx(Bitmap))"
        );
        assert_eq!(refine(&plan), None);
    }

    #[test]
    fn auto_moves_a_broad_and_condition_to_refine() {
        let plan = plan_filter("x < 50 AND y = 3", auto());
        assert_eq!(index_query(&plan).unwrap(), "[y = 3]@y_idx(Bitmap)");
        assert_eq!(refine(&plan).unwrap(), "x < Int32(50)");
        assert!(plan.skip_recheck);
        assert_eq!(
            decisions(&plan),
            vec![
                ("[y = 3]@y_idx(Bitmap)".to_string(), IndexDecision::Index),
                ("[x < 50]@x_idx(BTree)".to_string(), IndexDecision::Refine),
            ]
        );
        assert_eq!(
            plan.index_choices[1].to_string(),
            "[x < 50]@x_idx(BTree) est=45.00%..45.00% max=10.00% -> refine"
        );
    }

    #[test]
    fn auto_searches_kept_conditions_most_selective_first() {
        let plan = plan_filter("x < 9 AND y = 3", auto());
        assert_eq!(
            index_query(&plan).unwrap(),
            "AND([y = 3]@y_idx(Bitmap),[x < 9]@x_idx(BTree))"
        );
        assert_eq!(refine(&plan), None);
    }

    #[test]
    fn auto_keeps_a_condition_without_an_estimate() {
        let plan = plan_filter("z > 90 AND x > 10", auto());
        assert_eq!(index_query(&plan).unwrap(), "[z > 90]@z_idx(BTree)");
        assert_eq!(refine(&plan).unwrap(), "x > Int32(10)");
        assert_eq!(plan.index_choices[0].estimate, None);
        assert!(
            plan.index_choices[0]
                .to_string()
                .ends_with("est=none max=10.00% -> index")
        );
    }

    #[test]
    fn auto_scans_when_every_condition_is_broad() {
        let plan = plan_filter("x < 50 AND y > 30", auto());
        assert_eq!(index_query(&plan), None);
        assert_eq!(refine(&plan).unwrap(), "x < Int32(50) AND y > Int32(30)");
    }

    // The bitmap threshold (25%) is higher than the B-tree one (10%), and an
    // OR uses the lower threshold of its branches.
    #[rstest]
    #[case::selective_branches("x < 4 OR y < 4", IndexDecision::Index)]
    #[case::summed_branches_too_broad("x < 7 OR y < 7", IndexDecision::Refine)]
    #[case::bitmap_only("y < 12 OR y > 87", IndexDecision::Index)]
    #[case::bitmap_only_too_broad("y < 16 OR y > 83", IndexDecision::Refine)]
    fn auto_sums_the_branches_of_an_or(#[case] filter: &str, #[case] expected: IndexDecision) {
        let plan = plan_filter(filter, auto());
        let [choice] = plan.index_choices.as_slice() else {
            panic!("expected one choice, got {:?}", plan.index_choices);
        };
        assert_eq!(choice.decision, expected);
        assert_eq!(plan.index_query.is_some(), expected == IndexDecision::Index);
    }

    #[test]
    fn auto_estimates_not_as_the_false_rows() {
        let plan = plan_filter("NOT (y = 3)", auto());
        let [choice] = plan.index_choices.as_slice() else {
            panic!("expected one choice, got {:?}", plan.index_choices);
        };
        // 1 - 0.9% matching - 10% NULL
        let estimate = choice.estimate.unwrap();
        assert!((estimate.lower - 0.891).abs() < 1e-9, "{estimate:?}");
        assert_eq!(choice.decision, IndexDecision::Refine);
        assert_eq!(index_query(&plan), None);

        let broad_value_plan = plan_filter("NOT (y < 90)", auto());
        assert_eq!(
            broad_value_plan.index_choices[0].decision,
            IndexDecision::Index
        );
        assert!(broad_value_plan.index_query.is_some());
    }

    #[rstest]
    #[case::btree_negative(SelectivityThresholds { btree: -0.1, ..Default::default() }, "btree")]
    #[case::bitmap_above_one(SelectivityThresholds { bitmap: 1.5, ..Default::default() }, "bitmap")]
    #[case::other_nan(SelectivityThresholds { other: f64::NAN, ..Default::default() }, "other")]
    fn invalid_thresholds_are_rejected(
        #[case] thresholds: SelectivityThresholds,
        #[case] name: &str,
    ) {
        let error = ScalarIndexUsage::Auto(thresholds).validate().unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&format!("'{name}'")), "{error}");
    }

    #[rstest]
    #[case::always("always", ScalarIndexUsage::Always)]
    #[case::auto("AUTO", ScalarIndexUsage::auto())]
    fn usage_parses(#[case] value: &str, #[case] expected: ScalarIndexUsage) {
        assert_eq!(value.parse::<ScalarIndexUsage>().unwrap(), expected);
    }
}

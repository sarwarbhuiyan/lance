// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Gather the estimates [`ScalarIndexUsage::Auto`] plans with.
//!
//! Filter planning is synchronous, and an estimate needs an open index. So a
//! planner first plans the filter as usual, opens the index of each search in
//! the plan and asks it for an estimate, then plans again with the estimates.
//! Opening goes through the index cache, so the searches that run afterwards
//! reuse the open indices.

use datafusion_expr::Expr;
use futures::future::try_join_all;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::expression::{
    IndexInformationProvider, ScalarIndexExpr, ScalarIndexLoader, ScalarIndexSearch,
    SelectivityEstimate, SelectivityThresholds, apply_scalar_indices,
};
use log::warn;

use crate::Result;
use crate::dataset::Dataset;
use crate::index::loading::ScalarIndexInfo;

/// Estimate the share of rows each search of `expr`'s index plan matches.
///
/// A search is left out when its threshold is 1, since no estimate can move
/// it off its index; when its column is not a top-level field, since the
/// refine expression can only name top-level columns; when its index cannot
/// estimate it; when its fragment coverage is unknown; or when a covered
/// fragment has no physical row count. Such a search keeps its index.
pub async fn estimate_planned_searches(
    dataset: &Dataset,
    expr: &Expr,
    index_info: &ScalarIndexInfo,
    thresholds: &SelectivityThresholds,
) -> Result<Vec<(ScalarIndexSearch, SelectivityEstimate)>> {
    let Some(index_query) = apply_scalar_indices(expr.clone(), index_info)?.scalar_query else {
        return Ok(Vec::new());
    };
    let mut searches = Vec::new();
    collect_searches(&index_query, &mut searches);
    let schema = dataset.schema();
    let estimates = try_join_all(
        searches
            .into_iter()
            .filter(|search| {
                thresholds.for_index_type(&search.index_type) < 1.0
                    && schema
                        .fields
                        .iter()
                        .any(|field| field.name == search.column)
            })
            .map(|search| estimate_search(dataset, index_info, search)),
    )
    .await?;
    Ok(estimates.into_iter().flatten().collect())
}

fn collect_searches(expr: &ScalarIndexExpr, searches: &mut Vec<ScalarIndexSearch>) {
    match expr {
        ScalarIndexExpr::Query(search) => {
            if !searches.contains(search) {
                searches.push(search.clone());
            }
        }
        ScalarIndexExpr::Not(inner) => collect_searches(inner, searches),
        ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
            collect_searches(lhs, searches);
            collect_searches(rhs, searches);
        }
    }
}

async fn estimate_search(
    dataset: &Dataset,
    index_info: &ScalarIndexInfo,
    search: ScalarIndexSearch,
) -> Result<Option<(ScalarIndexSearch, SelectivityEstimate)>> {
    let Some(total_rows) = covered_rows(dataset, index_info, &search) else {
        return Ok(None);
    };
    let metrics = NoOpMetricsCollector;
    // A failed estimate only costs the choice: the search keeps its index,
    // and a real failure to read the index surfaces when the search runs.
    let estimate = match dataset
        .load_index(&search.column, &search.index_name, &metrics)
        .await
    {
        Ok(index) => {
            index
                .estimate_matching_rows(search.query.as_ref(), &metrics)
                .await
        }
        Err(error) => Err(error),
    };
    let estimate = match estimate {
        Ok(estimate) => estimate,
        Err(error) => {
            warn!(
                "Could not estimate the rows index '{}' matches for {}: {error}",
                search.index_name,
                search.query.format(&search.column)
            );
            None
        }
    };
    Ok(estimate
        .and_then(|estimate| SelectivityEstimate::from_rows(&estimate, total_rows))
        .map(|estimate| (search, estimate)))
}

/// The physical rows of the dataset fragments `search`'s index covers.
fn covered_rows(
    dataset: &Dataset,
    index_info: &ScalarIndexInfo,
    search: &ScalarIndexSearch,
) -> Option<u64> {
    let coverage = index_info.fragment_bitmap(&search.column, &search.index_name)?;
    dataset
        .fragments()
        .iter()
        .filter(|fragment| coverage.contains(fragment.id as u32))
        .try_fold(0_u64, |rows, fragment| {
            rows.checked_add(u64::try_from(fragment.physical_rows?).ok()?)
        })
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compares `ScalarIndexUsage::Always` and `ScalarIndexUsage::Auto` against a
//! plain scan on a synthetic table, over a sweep of filter selectivities.
//!
//! Run with `cargo bench -p lance --profile release-with-debug --bench scalar_index_usage`.
//! `LANCE_INDEX_USAGE_BENCH_ROWS` sets the table size (10M rows by default).
//!
//! Columns: `ts` (B-tree) and `bucket` (bitmap, 1,000 values) are permutations
//! of the row number spread over every fragment, so `ts < k` and
//! `bucket < k` match an exact share of rows; `code` (bitmap, 100,000
//! values) is the same with many small postings; `task` (bitmap, 100 values)
//! matches 1% of rows per value.

use std::{env, hint::black_box, sync::Arc};

use arrow_array::{Float64Array, Int64Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use criterion::{Criterion, criterion_group, criterion_main};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::dataset::scanner::ScalarIndexUsage;
use lance::index::DatasetIndexExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

const BATCH_ROWS: i64 = 100_000;
// Odd multipliers coprime with any power of ten, so `(row * M) % n` is a
// permutation of `0..n` for the default table sizes.
const TS_MULTIPLIER: i64 = 7_919;
const BUCKET_MULTIPLIER: i64 = 104_729;
const CODE_MULTIPLIER: i64 = 15_485_863;

fn table_rows() -> i64 {
    env::var("LANCE_INDEX_USAGE_BENCH_ROWS")
        .map(|rows| rows.parse().unwrap())
        .unwrap_or(10_000_000)
}

async fn build_dataset(uri: &str, rows: i64) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("bucket", DataType::Int64, false),
        Field::new("task", DataType::Int64, false),
        Field::new("code", DataType::Int64, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let batch_schema = schema.clone();
    let batches = (0..rows).step_by(BATCH_ROWS as usize).map(move |start| {
        let ids = start..(start + BATCH_ROWS).min(rows);
        RecordBatch::try_new(
            batch_schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(Int64Array::from_iter_values(
                    ids.clone().map(|id| (id * TS_MULTIPLIER) % rows),
                )),
                Arc::new(Int64Array::from_iter_values(
                    ids.clone()
                        .map(|id| (id * BUCKET_MULTIPLIER) % rows * 1_000 / rows),
                )),
                Arc::new(Int64Array::from_iter_values(ids.clone().map(|id| id % 100))),
                Arc::new(Int64Array::from_iter_values(
                    ids.clone()
                        .map(|id| (id * CODE_MULTIPLIER) % rows * 100_000 / rows),
                )),
                Arc::new(Float64Array::from_iter_values(ids.map(|id| id as f64))),
            ],
        )
    });
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches, schema),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    for (column, index) in [
        ("ts", BuiltinIndexType::BTree),
        ("bucket", BuiltinIndexType::Bitmap),
        ("task", BuiltinIndexType::Bitmap),
        ("code", BuiltinIndexType::Bitmap),
    ] {
        dataset
            .create_index(
                &[column],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::for_builtin(index),
                true,
            )
            .await
            .unwrap();
    }
    dataset
}

#[derive(Clone, Copy, Debug)]
enum Plan {
    Scan,
    Always,
    Auto,
}

async fn count_matches(dataset: &Dataset, filter: &str, plan: Plan) -> usize {
    let mut scan = dataset.scan();
    scan.filter(filter)
        .unwrap()
        .project(&["id", "value"])
        .unwrap();
    match plan {
        Plan::Scan => {
            scan.use_scalar_index(false);
        }
        Plan::Always => {
            scan.scalar_index_usage(ScalarIndexUsage::Always).unwrap();
        }
        Plan::Auto => {
            scan.scalar_index_usage(ScalarIndexUsage::auto()).unwrap();
        }
    }
    scan.try_into_stream()
        .await
        .unwrap()
        .try_fold(0, |rows, batch| async move { Ok(rows + batch.num_rows()) })
        .await
        .unwrap()
}

fn bench_scalar_index_usage(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let rows = table_rows();
    let test_dir = TempStrDir::default();
    let dataset = runtime.block_on(build_dataset(&test_dir, rows));

    let share = |fraction: f64| (rows as f64 * fraction) as i64;
    let mut cases = vec![
        (
            "and/task=42,ts<89%".to_string(),
            format!("task = 42 AND ts < {}", share(0.89)),
        ),
        (
            "and/task=42,bucket<89%".to_string(),
            "task = 42 AND bucket < 890".to_string(),
        ),
        (
            "and/task=42,code<89%".to_string(),
            "task = 42 AND code < 89000".to_string(),
        ),
    ];
    for fraction in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.9] {
        let percent = fraction * 100.0;
        cases.push((
            format!("btree/ts<{percent}%"),
            format!("ts < {}", share(fraction)),
        ));
        cases.push((
            format!("bitmap/bucket<{percent}%"),
            format!("bucket < {}", (1_000.0 * fraction) as i64),
        ));
        cases.push((
            format!("bitmap/code<{percent}%"),
            format!("code < {}", (100_000.0 * fraction) as i64),
        ));
    }

    let mut group = c.benchmark_group("scalar_index_usage");
    for (name, filter) in &cases {
        let expected = runtime.block_on(count_matches(&dataset, filter, Plan::Scan));
        for plan in [Plan::Scan, Plan::Always, Plan::Auto] {
            // Also warms the index cache before timing.
            assert_eq!(
                runtime.block_on(count_matches(&dataset, filter, plan)),
                expected,
                "{name} {plan:?}"
            );
            group.bench_function(format!("{name}/{plan:?}"), |b| {
                b.to_async(&runtime)
                    .iter(|| async { black_box(count_matches(&dataset, filter, plan).await) });
            });
        }
    }
    group.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_scalar_index_usage
);
criterion_main!(benches);

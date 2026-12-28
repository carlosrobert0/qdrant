//! Searching a vector name that the segments have but the collection config does not
//! declare (e.g. a snapshot with an extra sparse vector recovered into the collection).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::Arc;

use ahash::AHashMap;
use common::ambient::{self, AmbientContext, AmbientFutureExt};
use common::budget::ResourceBudget;
use segment::data_types::vectors::NamedQuery;
use segment::types::Distance;
use shard::query::query_enum::QueryEnum;
use shard::search::{CoreSearchRequest, CoreSearchRequestBatch};
use sparse::common::sparse_vector::SparseVector;
use tempfile::Builder;

use crate::collection::Collection;
use crate::config::{CollectionConfigInternal, CollectionParams, WalConfig};
use crate::operations::CollectionUpdateOperations;
use crate::operations::point_ops::{
    PointInsertOperationsInternal, PointOperations, PointStructPersisted, VectorPersisted,
    VectorStructPersisted, WriteOrdering,
};
use crate::operations::shard_selector_internal::ShardSelectorInternal;
use crate::operations::shared_storage_config::SharedStorageConfig;
use crate::operations::types::{CollectionError, SparseVectorParams, VectorsConfig};
use crate::operations::vector_params_builder::VectorParamsBuilder;
use crate::optimizers_builder::OptimizersConfig;
use crate::shards::channel_service::ChannelService;
use crate::shards::collection_shard_distribution::CollectionShardDistribution;
use crate::shards::replica_set::replica_set_state::ReplicaState;
use crate::shards::shard::{PeerId, ShardId};

const PEER_ID: PeerId = 1;
const COLLECTION_NAME: &str = "test";

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(target_os = "windows", ignore = "too slow on Windows CI")]
async fn search_of_vector_missing_from_config_is_bad_input() {
    let _scope = ambient::async_test_guard();
    let collection_dir = Builder::new().prefix("smv_coll").tempdir().unwrap();
    let snapshots_dir = Builder::new().prefix("smv_snap").tempdir().unwrap();

    let mut dense_vectors = BTreeMap::new();
    dense_vectors.insert(
        "d".to_string(),
        VectorParamsBuilder::new(4, Distance::Dot).build(),
    );
    let config = CollectionConfigInternal {
        params: CollectionParams {
            vectors: VectorsConfig::Multi(dense_vectors),
            sparse_vectors: Some(BTreeMap::from([(
                "s".to_string(),
                SparseVectorParams {
                    index: None,
                    modifier: None,
                },
            )])),
            shard_number: NonZeroU32::new(1).unwrap(),
            replication_factor: NonZeroU32::new(1).unwrap(),
            write_consistency_factor: NonZeroU32::new(1).unwrap(),
            ..CollectionParams::empty()
        },
        optimizer_config: OptimizersConfig {
            deleted_threshold: 0.9,
            vacuum_min_vector_number: 1000,
            default_segment_number: 1,
            max_segment_size: None,
            #[expect(deprecated)]
            memmap_threshold: None,
            indexing_threshold: Some(50_000),
            flush_interval_sec: 30,
            max_optimization_threads: Some(0),
            prevent_unoptimized: None,
        },
        wal_config: WalConfig {
            wal_capacity_mb: 1,
            wal_segments_ahead: 0,
            wal_retain_closed: 1,
        },
        hnsw_config: Default::default(),
        quantization_config: Default::default(),
        strict_mode_config: Default::default(),
        uuid: None,
        metadata: None,
        created_at: None,
        rescoring_strategy: crate::config::RescoringStrategy::Auto,
    };

    let shards: AHashMap<ShardId, HashSet<PeerId>> =
        AHashMap::from_iter([(0, HashSet::from([PEER_ID]))]);

    let collection = Collection::new(
        COLLECTION_NAME.to_string(),
        PEER_ID,
        collection_dir.path(),
        snapshots_dir.path(),
        &config,
        Arc::new(SharedStorageConfig::default()),
        CollectionShardDistribution { shards },
        None,
        ChannelService::default(),
        Arc::new(|_, _, _| {}),
        Arc::new(|_| {}),
        Arc::new(|_, _| {}),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await
    .unwrap();

    collection
        .set_shard_replica_state(0, PEER_ID, ReplicaState::Active, None)
        .await
        .unwrap();

    let sparse_vector = SparseVector::new(vec![3], vec![1.5]).unwrap();
    let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
        PointInsertOperationsInternal::PointsList(vec![PointStructPersisted {
            id: 1.into(),
            vector: VectorStructPersisted::Named(HashMap::from([(
                "s".to_string(),
                VectorPersisted::Sparse(sparse_vector.clone()),
            )])),
            payload: None,
        }]),
    ));
    collection
        .update_from_client_simple(upsert, true, None, WriteOrdering::default())
        .measured(AmbientContext::new())
        .await
        .unwrap();

    collection.stop_gracefully().await;
    drop(collection);

    // The segments keep `s`, but the config no longer declares it.
    let mut persisted = CollectionConfigInternal::load(collection_dir.path()).unwrap();
    persisted.params.sparse_vectors = None;
    persisted.save(collection_dir.path()).unwrap();

    let collection = Collection::load(
        COLLECTION_NAME.to_string(),
        PEER_ID,
        collection_dir.path(),
        snapshots_dir.path(),
        Arc::new(SharedStorageConfig::default()),
        ChannelService::default(),
        Arc::new(|_, _, _| {}),
        Arc::new(|_| {}),
        Arc::new(|_, _| {}),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await;

    let request = CoreSearchRequestBatch {
        searches: vec![CoreSearchRequest {
            query: QueryEnum::Nearest(NamedQuery::new(sparse_vector.into(), "s")),
            filter: None,
            params: None,
            limit: 10,
            offset: 0,
            with_payload: None,
            with_vector: None,
            score_threshold: None,
        }],
    };
    let error = collection
        .core_search_batch(request, None, None, ShardSelectorInternal::All, None)
        .measured(AmbientContext::new())
        .await
        .unwrap_err();

    assert!(
        matches!(&error, CollectionError::BadInput { description } if description.contains("`s`")),
        "unexpected error: {error:?}",
    );

    collection.stop_gracefully().await;
}

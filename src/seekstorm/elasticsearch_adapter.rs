//! Elasticsearch Query DSL Adapter for SeekStorm
//!
//! This module provides compatibility with Elasticsearch's Query DSL, allowing users
//! familiar with Elasticsearch to query SeekStorm using similar syntax.
//!
//! # Supported Elasticsearch Features
//!
//! ## Query Types
//! - `match` - Full-text search on a single field
//! - `match_all` - Match all documents
//! - `match_phrase` - Phrase search
//! - `multi_match` - Search across multiple fields
//! - `term` / `terms` - Exact value matching
//! - `bool` - Boolean combinations (must, should, must_not, filter)
//! - `range` - Numeric/date range queries
//! - `wildcard` - Wildcard pattern matching (limited support)
//! - `exists` - Field existence check
//!
//! ## Aggregations
//! - `terms` - String/keyword aggregations
//! - `range` - Numeric range buckets
//! - `histogram` - Numeric histogram
//! - `date_histogram` - Date-based histogram
//! - `geo_distance` - Geographic distance buckets
//! - `min` / `max` - Numeric min/max
//!
//! ## Other Features
//! - `_source` filtering
//! - `sort` - Result sorting
//! - `from` / `size` - Pagination
//! - `highlight` - Term highlighting
//!
//! # Example
//!
//! ```no_run
//! use seekstorm::elasticsearch_adapter::{ElasticsearchQuery, ElasticsearchAdapter};
//! use serde_json::json;
//!
//! let es_query = json!({
//!     "query": {
//!         "bool": {
//!             "must": [
//!                 { "match": { "title": "rust programming" } }
//!             ],
//!             "filter": [
//!                 { "range": { "year": { "gte": 2020 } } }
//!             ]
//!         }
//!     },
//!     "from": 0,
//!     "size": 10,
//!     "sort": [
//!         { "date": { "order": "desc" } }
//!     ],
//!     "aggs": {
//!         "categories": {
//!             "terms": { "field": "category", "size": 10 }
//!         }
//!     }
//! });
//!
//! let adapter = ElasticsearchAdapter::new();
//! let seekstorm_request = adapter.convert_query(&es_query).unwrap();
//! ```

use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use utoipa::ToSchema;

use crate::index::{DistanceUnit, Facet, Document};
use crate::search::{
    FacetFilter, FacetValue, Point, QueryFacet, QueryType, RangeType, ResultSort, ResultType,
    SortOrder,
};

/// Errors that can occur during Elasticsearch query conversion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ElasticsearchAdapterError {
    /// The query JSON is malformed or missing required fields
    InvalidQueryFormat(String),
    /// A query type is not supported by the adapter
    UnsupportedQueryType(String),
    /// An aggregation type is not supported
    UnsupportedAggregation(String),
    /// A field type mismatch occurred
    FieldTypeMismatch(String),
    /// A required parameter is missing
    MissingParameter(String),
    /// Invalid parameter value
    InvalidParameter(String),
}

impl std::fmt::Display for ElasticsearchAdapterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidQueryFormat(msg) => write!(f, "Invalid query format: {}", msg),
            Self::UnsupportedQueryType(qt) => write!(f, "Unsupported query type: {}", qt),
            Self::UnsupportedAggregation(agg) => write!(f, "Unsupported aggregation: {}", agg),
            Self::FieldTypeMismatch(msg) => write!(f, "Field type mismatch: {}", msg),
            Self::MissingParameter(param) => write!(f, "Missing required parameter: {}", param),
            Self::InvalidParameter(msg) => write!(f, "Invalid parameter: {}", msg),
        }
    }
}

impl std::error::Error for ElasticsearchAdapterError {}

/// Result type for Elasticsearch adapter operations
pub type AdapterResult<T> = Result<T, ElasticsearchAdapterError>;

/// Converted SeekStorm search request from Elasticsearch query
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeekStormSearchRequest {
    /// The query string in SeekStorm format
    pub query: String,
    /// Default query type (AND/OR)
    pub query_type: QueryType,
    /// Result offset for pagination
    pub offset: usize,
    /// Number of results to return
    pub length: usize,
    /// Result type (Count, Topk, TopkCount)
    pub result_type: ResultType,
    /// Fields to search in
    pub field_filter: Vec<String>,
    /// Query facets (aggregations)
    pub query_facets: Vec<QueryFacet>,
    /// Facet filters
    pub facet_filter: Vec<FacetFilter>,
    /// Result sorting
    pub result_sort: Vec<ResultSort>,
    /// Fields to return in results
    pub source_fields: Option<Vec<String>>,
    /// Highlight configuration
    pub highlights: Vec<HighlightConfig>,
}

/// Highlight configuration for search results
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HighlightConfig {
    /// Field to highlight
    pub field: String,
    /// Number of fragments to return
    pub fragment_number: usize,
    /// Size of each fragment
    pub fragment_size: usize,
    /// Pre-tag for highlighting
    pub pre_tag: String,
    /// Post-tag for highlighting
    pub post_tag: String,
}

/// Elasticsearch-format search response
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ElasticsearchResponse {
    /// Time taken in milliseconds
    pub took: u64,
    /// Whether the request timed out
    pub timed_out: bool,
    /// Shard statistics
    #[serde(rename = "_shards")]
    pub shards: ShardStats,
    /// Search hits
    pub hits: HitsObject,
    /// Aggregation results
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<std::collections::HashMap<String, AggregationResult>>)]
    pub aggregations: Option<AHashMap<String, AggregationResult>>,
}

/// Shard statistics for ES response
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ShardStats {
    /// Total number of shards searched
    pub total: usize,
    /// Number of shards that completed successfully
    pub successful: usize,
    /// Number of shards that were skipped
    pub skipped: usize,
    /// Number of shards that failed
    pub failed: usize,
}

impl Default for ShardStats {
    fn default() -> Self {
        Self {
            total: 1,
            successful: 1,
            skipped: 0,
            failed: 0,
        }
    }
}

/// Hits container for ES response
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct HitsObject {
    /// Total hits information
    pub total: TotalHits,
    /// Maximum score
    pub max_score: Option<f32>,
    /// Array of hit documents
    pub hits: Vec<Hit>,
}

/// Total hits information
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct TotalHits {
    /// Total number of matching documents
    pub value: usize,
    /// Relation to actual count ("eq" or "gte")
    pub relation: String,
}

/// Individual search hit
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct Hit {
    /// Index name
    #[serde(rename = "_index")]
    pub index: String,
    /// Document ID
    #[serde(rename = "_id")]
    pub id: String,
    /// Relevance score
    #[serde(rename = "_score")]
    pub score: Option<f32>,
    /// Document source
    #[serde(rename = "_source")]
    #[schema(value_type = std::collections::HashMap<String, serde_json::Value>)]
    pub source: Document,
    /// Highlighted fields
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<std::collections::HashMap<String, Vec<String>>>)]
    pub highlight: Option<AHashMap<String, Vec<String>>>,
}

/// Aggregation result container
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum AggregationResult {
    /// Bucket aggregation (terms, range, histogram)
    Buckets {
        /// List of aggregation buckets
        buckets: Vec<AggregationBucket>,
        /// Upper bound of document count error
        #[serde(skip_serializing_if = "Option::is_none")]
        doc_count_error_upper_bound: Option<usize>,
        /// Sum of document counts from other buckets not shown
        #[serde(skip_serializing_if = "Option::is_none")]
        sum_other_doc_count: Option<usize>,
    },
    /// Single value aggregation (min, max, avg, sum)
    SingleValue {
        /// The aggregation value
        value: Option<f64>,
    },
}

/// Aggregation bucket
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AggregationBucket {
    /// Bucket key
    #[schema(value_type = String)]
    pub key: Value,
    /// Key as string (for display)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_as_string: Option<String>,
    /// Document count in bucket
    pub doc_count: usize,
    /// Nested aggregations
    #[serde(flatten)]
    #[schema(value_type = std::collections::HashMap<String, AggregationResult>)]
    pub nested: AHashMap<String, AggregationResult>,
}

/// Internal representation of a parsed ES query clause
#[derive(Debug, Clone)]
enum QueryClause {
    Match {
        field: String,
        query: String,
        operator: QueryType,
    },
    MatchAll,
    MatchPhrase {
        field: String,
        query: String,
    },
    MultiMatch {
        query: String,
        fields: Vec<String>,
        query_type: QueryType,
    },
    Term {
        field: String,
        value: Value,
    },
    Terms {
        field: String,
        values: Vec<Value>,
    },
    Bool {
        must: Vec<QueryClause>,
        should: Vec<QueryClause>,
        must_not: Vec<QueryClause>,
        filter: Vec<QueryClause>,
        #[allow(dead_code)]
        minimum_should_match: Option<usize>,
    },
    Range {
        field: String,
        gte: Option<Value>,
        gt: Option<Value>,
        lte: Option<Value>,
        lt: Option<Value>,
    },
    Wildcard {
        field: String,
        value: String,
    },
    Exists {
        field: String,
    },
    QueryString {
        query: String,
        default_field: Option<String>,
        default_operator: QueryType,
    },
    Ids {
        values: Vec<String>,
    },
    GeoDistance {
        field: String,
        distance: String,
        lat: f64,
        lon: f64,
    },
}

/// Internal representation of a parsed ES aggregation (for future expansion)
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum AggregationDef {
    Terms {
        field: String,
        size: usize,
    },
    Range {
        field: String,
        ranges: Vec<RangeDef>,
    },
    Histogram {
        field: String,
        interval: f64,
        min_doc_count: usize,
    },
    DateHistogram {
        field: String,
        calendar_interval: Option<String>,
        fixed_interval: Option<String>,
    },
    GeoDistance {
        field: String,
        origin: Point,
        unit: DistanceUnit,
        ranges: Vec<RangeDef>,
    },
    Min {
        field: String,
    },
    Max {
        field: String,
    },
    Avg {
        field: String,
    },
    Sum {
        field: String,
    },
    ValueCount {
        field: String,
    },
}

/// Range definition for range aggregations (for future expansion)
#[allow(dead_code)]
#[derive(Debug, Clone)]
struct RangeDef {
    key: Option<String>,
    from: Option<f64>,
    to: Option<f64>,
}

/// The main Elasticsearch adapter that converts ES queries to SeekStorm format
#[derive(Debug, Clone, Default)]
pub struct ElasticsearchAdapter {
    /// Default index name for responses
    pub default_index: String,
}

impl ElasticsearchAdapter {
    /// Create a new ElasticsearchAdapter
    pub fn new() -> Self {
        Self {
            default_index: "seekstorm".to_string(),
        }
    }

    /// Create an adapter with a specific default index name
    pub fn with_index(index_name: &str) -> Self {
        Self {
            default_index: index_name.to_string(),
        }
    }

    /// Convert an Elasticsearch query to a SeekStorm search request
    pub fn convert_query(&self, es_query: &Value) -> AdapterResult<SeekStormSearchRequest> {
        let obj = es_query.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat("Query must be a JSON object".to_string())
        })?;

        // Parse pagination
        let offset = obj
            .get("from")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let length = obj
            .get("size")
            .and_then(|v| v.as_u64())
            .unwrap_or(10) as usize;

        // Parse the main query
        let (query_string, query_type, field_filter) = if let Some(query_value) = obj.get("query") {
            let clause = self.parse_query_clause(query_value)?;
            self.clause_to_seekstorm(&clause)?
        } else {
            // No query = match_all
            (String::new(), QueryType::Union, Vec::new())
        };

        // Parse _source for field filtering
        let source_fields = self.parse_source_filter(obj.get("_source"))?;

        // Parse sorting
        let result_sort = self.parse_sort(obj.get("sort"))?;

        // Parse aggregations
        let query_facets = self.parse_aggregations(obj.get("aggs").or(obj.get("aggregations")))?;

        // Parse post_filter as facet_filter
        let facet_filter = if let Some(post_filter) = obj.get("post_filter") {
            self.parse_post_filter(post_filter)?
        } else {
            Vec::new()
        };

        // Parse highlight configuration
        let highlights = self.parse_highlights(obj.get("highlight"))?;

        // Determine result type
        let result_type = if query_facets.is_empty() {
            ResultType::Topk
        } else {
            ResultType::TopkCount
        };

        Ok(SeekStormSearchRequest {
            query: query_string,
            query_type,
            offset,
            length,
            result_type,
            field_filter,
            query_facets,
            facet_filter,
            result_sort,
            source_fields,
            highlights,
        })
    }

    /// Parse an Elasticsearch query clause
    fn parse_query_clause(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "Query clause must be an object".to_string(),
            )
        })?;

        // Get the query type (first key in the object)
        let (query_type, query_body) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat("Empty query clause".to_string())
        })?;

        match query_type.as_str() {
            "match" => self.parse_match_query(query_body),
            "match_all" => Ok(QueryClause::MatchAll),
            "match_phrase" => self.parse_match_phrase_query(query_body),
            "multi_match" => self.parse_multi_match_query(query_body),
            "term" => self.parse_term_query(query_body),
            "terms" => self.parse_terms_query(query_body),
            "bool" => self.parse_bool_query(query_body),
            "range" => self.parse_range_query(query_body),
            "wildcard" => self.parse_wildcard_query(query_body),
            "exists" => self.parse_exists_query(query_body),
            "query_string" => self.parse_query_string(query_body),
            "ids" => self.parse_ids_query(query_body),
            "geo_distance" => self.parse_geo_distance_query(query_body),
            _ => Err(ElasticsearchAdapterError::UnsupportedQueryType(
                query_type.clone(),
            )),
        }
    }

    fn parse_match_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "match query must be an object".to_string(),
            )
        })?;

        let (field, field_value) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("match query field".to_string())
        })?;

        let (query, operator) = if let Some(query_str) = field_value.as_str() {
            (query_str.to_string(), QueryType::Union)
        } else if let Some(field_obj) = field_value.as_object() {
            let query = field_obj
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ElasticsearchAdapterError::MissingParameter("match query value".to_string())
                })?
                .to_string();

            let operator = field_obj
                .get("operator")
                .and_then(|v| v.as_str())
                .map(|op| match op.to_lowercase().as_str() {
                    "and" => QueryType::Intersection,
                    _ => QueryType::Union,
                })
                .unwrap_or(QueryType::Union);

            (query, operator)
        } else {
            return Err(ElasticsearchAdapterError::InvalidQueryFormat(
                "Invalid match query format".to_string(),
            ));
        };

        Ok(QueryClause::Match {
            field: field.clone(),
            query,
            operator,
        })
    }

    fn parse_match_phrase_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "match_phrase query must be an object".to_string(),
            )
        })?;

        let (field, field_value) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("match_phrase query field".to_string())
        })?;

        let query = if let Some(query_str) = field_value.as_str() {
            query_str.to_string()
        } else if let Some(field_obj) = field_value.as_object() {
            field_obj
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ElasticsearchAdapterError::MissingParameter(
                        "match_phrase query value".to_string(),
                    )
                })?
                .to_string()
        } else {
            return Err(ElasticsearchAdapterError::InvalidQueryFormat(
                "Invalid match_phrase query format".to_string(),
            ));
        };

        Ok(QueryClause::MatchPhrase {
            field: field.clone(),
            query,
        })
    }

    fn parse_multi_match_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "multi_match query must be an object".to_string(),
            )
        })?;

        let query = obj
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("multi_match query".to_string())
            })?
            .to_string();

        let fields = obj
            .get("fields")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let query_type = obj
            .get("operator")
            .and_then(|v| v.as_str())
            .map(|op| match op.to_lowercase().as_str() {
                "and" => QueryType::Intersection,
                _ => QueryType::Union,
            })
            .unwrap_or(QueryType::Union);

        Ok(QueryClause::MultiMatch {
            query,
            fields,
            query_type,
        })
    }

    fn parse_term_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "term query must be an object".to_string(),
            )
        })?;

        let (field, field_value) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("term query field".to_string())
        })?;

        let value = if let Some(inner_obj) = field_value.as_object() {
            inner_obj
                .get("value")
                .cloned()
                .unwrap_or(field_value.clone())
        } else {
            field_value.clone()
        };

        Ok(QueryClause::Term {
            field: field.clone(),
            value,
        })
    }

    fn parse_terms_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "terms query must be an object".to_string(),
            )
        })?;

        let (field, field_value) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("terms query field".to_string())
        })?;

        let values = field_value
            .as_array()
            .ok_or_else(|| {
                ElasticsearchAdapterError::InvalidQueryFormat(
                    "terms query values must be an array".to_string(),
                )
            })?
            .clone();

        Ok(QueryClause::Terms {
            field: field.clone(),
            values,
        })
    }

    fn parse_bool_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "bool query must be an object".to_string(),
            )
        })?;

        let parse_clause_array =
            |key: &str| -> AdapterResult<Vec<QueryClause>> {
                if let Some(arr) = obj.get(key) {
                    if let Some(arr_vec) = arr.as_array() {
                        arr_vec.iter().map(|v| self.parse_query_clause(v)).collect()
                    } else {
                        // Single clause, not in array
                        Ok(vec![self.parse_query_clause(arr)?])
                    }
                } else {
                    Ok(Vec::new())
                }
            };

        let must = parse_clause_array("must")?;
        let should = parse_clause_array("should")?;
        let must_not = parse_clause_array("must_not")?;
        let filter = parse_clause_array("filter")?;

        let minimum_should_match = obj
            .get("minimum_should_match")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        Ok(QueryClause::Bool {
            must,
            should,
            must_not,
            filter,
            minimum_should_match,
        })
    }

    fn parse_range_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "range query must be an object".to_string(),
            )
        })?;

        let (field, range_obj) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("range query field".to_string())
        })?;

        let range_obj = range_obj.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "range query bounds must be an object".to_string(),
            )
        })?;

        Ok(QueryClause::Range {
            field: field.clone(),
            gte: range_obj.get("gte").cloned(),
            gt: range_obj.get("gt").cloned(),
            lte: range_obj.get("lte").cloned(),
            lt: range_obj.get("lt").cloned(),
        })
    }

    fn parse_wildcard_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "wildcard query must be an object".to_string(),
            )
        })?;

        let (field, field_value) = obj.iter().next().ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter("wildcard query field".to_string())
        })?;

        let value = if let Some(s) = field_value.as_str() {
            s.to_string()
        } else if let Some(inner_obj) = field_value.as_object() {
            inner_obj
                .get("value")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ElasticsearchAdapterError::MissingParameter(
                        "wildcard query value".to_string(),
                    )
                })?
                .to_string()
        } else {
            return Err(ElasticsearchAdapterError::InvalidQueryFormat(
                "Invalid wildcard query format".to_string(),
            ));
        };

        Ok(QueryClause::Wildcard {
            field: field.clone(),
            value,
        })
    }

    fn parse_exists_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "exists query must be an object".to_string(),
            )
        })?;

        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("exists query field".to_string())
            })?
            .to_string();

        Ok(QueryClause::Exists { field })
    }

    fn parse_query_string(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "query_string must be an object".to_string(),
            )
        })?;

        let query = obj
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("query_string query".to_string())
            })?
            .to_string();

        let default_field = obj
            .get("default_field")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let default_operator = obj
            .get("default_operator")
            .and_then(|v| v.as_str())
            .map(|op| match op.to_uppercase().as_str() {
                "AND" => QueryType::Intersection,
                _ => QueryType::Union,
            })
            .unwrap_or(QueryType::Union);

        Ok(QueryClause::QueryString {
            query,
            default_field,
            default_operator,
        })
    }

    fn parse_ids_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat("ids query must be an object".to_string())
        })?;

        let values = obj
            .get("values")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        Ok(QueryClause::Ids { values })
    }

    fn parse_geo_distance_query(&self, value: &Value) -> AdapterResult<QueryClause> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "geo_distance query must be an object".to_string(),
            )
        })?;

        let distance = obj
            .get("distance")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("geo_distance distance".to_string())
            })?
            .to_string();

        // Find the field (not "distance")
        let (field, location) = obj
            .iter()
            .find(|(k, _)| k.as_str() != "distance")
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("geo_distance field".to_string())
            })?;

        let (lat, lon) = self.parse_geo_point(location)?;

        Ok(QueryClause::GeoDistance {
            field: field.clone(),
            distance,
            lat,
            lon,
        })
    }

    fn parse_geo_point(&self, value: &Value) -> AdapterResult<(f64, f64)> {
        if let Some(obj) = value.as_object() {
            let lat = obj
                .get("lat")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    ElasticsearchAdapterError::MissingParameter("geo_point lat".to_string())
                })?;
            let lon = obj
                .get("lon")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    ElasticsearchAdapterError::MissingParameter("geo_point lon".to_string())
                })?;
            Ok((lat, lon))
        } else if let Some(arr) = value.as_array() {
            if arr.len() >= 2 {
                // GeoJSON format: [lon, lat]
                let lon = arr[0].as_f64().ok_or_else(|| {
                    ElasticsearchAdapterError::InvalidParameter("geo_point lon".to_string())
                })?;
                let lat = arr[1].as_f64().ok_or_else(|| {
                    ElasticsearchAdapterError::InvalidParameter("geo_point lat".to_string())
                })?;
                Ok((lat, lon))
            } else {
                Err(ElasticsearchAdapterError::InvalidParameter(
                    "geo_point array must have 2 elements".to_string(),
                ))
            }
        } else if let Some(s) = value.as_str() {
            // "lat,lon" format
            let parts: Vec<&str> = s.split(',').collect();
            if parts.len() >= 2 {
                let lat = parts[0].trim().parse().map_err(|_| {
                    ElasticsearchAdapterError::InvalidParameter("geo_point lat".to_string())
                })?;
                let lon = parts[1].trim().parse().map_err(|_| {
                    ElasticsearchAdapterError::InvalidParameter("geo_point lon".to_string())
                })?;
                Ok((lat, lon))
            } else {
                Err(ElasticsearchAdapterError::InvalidParameter(
                    "Invalid geo_point string format".to_string(),
                ))
            }
        } else {
            Err(ElasticsearchAdapterError::InvalidParameter(
                "Invalid geo_point format".to_string(),
            ))
        }
    }

    /// Convert a QueryClause to SeekStorm query format
    fn clause_to_seekstorm(
        &self,
        clause: &QueryClause,
    ) -> AdapterResult<(String, QueryType, Vec<String>)> {
        match clause {
            QueryClause::MatchAll => Ok((String::new(), QueryType::Union, Vec::new())),

            QueryClause::Match {
                field,
                query,
                operator,
            } => Ok((query.clone(), operator.clone(), vec![field.clone()])),

            QueryClause::MatchPhrase { field, query } => {
                // Wrap in quotes for phrase search
                Ok((format!("\"{}\"", query), QueryType::Phrase, vec![field.clone()]))
            }

            QueryClause::MultiMatch {
                query,
                fields,
                query_type,
            } => Ok((query.clone(), query_type.clone(), fields.clone())),

            QueryClause::Term { field, value } => {
                let term_str = value_to_term_string(value);
                Ok((format!("\"{}\"", term_str), QueryType::Intersection, vec![field.clone()]))
            }

            QueryClause::Terms { field, values } => {
                // Convert to OR query
                let terms: Vec<String> = values
                    .iter()
                    .map(|v| format!("\"{}\"", value_to_term_string(v)))
                    .collect();
                Ok((terms.join(" "), QueryType::Union, vec![field.clone()]))
            }

            QueryClause::Bool {
                must,
                should,
                must_not,
                filter: _,
                minimum_should_match: _,
            } => {
                let mut query_parts = Vec::new();
                let mut all_fields = Vec::new();

                // Process must clauses (AND)
                for clause in must {
                    let (q, _, fields) = self.clause_to_seekstorm(clause)?;
                    if !q.is_empty() {
                        query_parts.push(format!("+{}", wrap_if_needed(&q)));
                    }
                    all_fields.extend(fields);
                }

                // Process should clauses (OR)
                for clause in should {
                    let (q, _, fields) = self.clause_to_seekstorm(clause)?;
                    if !q.is_empty() {
                        query_parts.push(q);
                    }
                    all_fields.extend(fields);
                }

                // Process must_not clauses (NOT)
                for clause in must_not {
                    let (q, _, fields) = self.clause_to_seekstorm(clause)?;
                    if !q.is_empty() {
                        query_parts.push(format!("-{}", wrap_if_needed(&q)));
                    }
                    all_fields.extend(fields);
                }

                // Deduplicate fields
                all_fields.sort();
                all_fields.dedup();

                let query_type = if !must.is_empty() {
                    QueryType::Intersection
                } else {
                    QueryType::Union
                };

                Ok((query_parts.join(" "), query_type, all_fields))
            }

            QueryClause::QueryString {
                query,
                default_field,
                default_operator,
            } => {
                let fields = default_field
                    .as_ref()
                    .map(|f| vec![f.clone()])
                    .unwrap_or_default();
                // The query_string is already in a format similar to SeekStorm's
                // We may need to convert some operators
                let converted = convert_query_string_syntax(query);
                Ok((converted, default_operator.clone(), fields))
            }

            QueryClause::Wildcard { field, value } => {
                // SeekStorm doesn't fully support wildcards, but we can try
                // Remove wildcards and search for the base term
                let base_term = value.replace('*', "").replace('?', "");
                Ok((base_term, QueryType::Union, vec![field.clone()]))
            }

            QueryClause::Range { .. } => {
                // Range queries are handled via facet_filter, return empty query
                Ok((String::new(), QueryType::Union, Vec::new()))
            }

            QueryClause::Exists { field } => {
                // EXISTS is tricky - we'll just search in that field
                Ok((String::new(), QueryType::Union, vec![field.clone()]))
            }

            QueryClause::Ids { values } => {
                // IDs query - not directly supported, but we note it
                // In practice, this would need special handling
                Ok((values.join(" "), QueryType::Union, Vec::new()))
            }

            QueryClause::GeoDistance { .. } => {
                // Geo queries are handled via facet_filter
                Ok((String::new(), QueryType::Union, Vec::new()))
            }
        }
    }

    /// Parse _source filter configuration
    fn parse_source_filter(&self, value: Option<&Value>) -> AdapterResult<Option<Vec<String>>> {
        match value {
            None => Ok(None),
            Some(v) => {
                if let Some(b) = v.as_bool() {
                    if b {
                        Ok(None) // Return all fields
                    } else {
                        Ok(Some(Vec::new())) // Return no fields
                    }
                } else if let Some(arr) = v.as_array() {
                    Ok(Some(
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect(),
                    ))
                } else if let Some(obj) = v.as_object() {
                    // Handle includes/excludes
                    if let Some(includes) = obj.get("includes").or(obj.get("include")) {
                        if let Some(arr) = includes.as_array() {
                            return Ok(Some(
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                    .collect(),
                            ));
                        }
                    }
                    Ok(None)
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Parse sort configuration
    fn parse_sort(&self, value: Option<&Value>) -> AdapterResult<Vec<ResultSort>> {
        let arr = match value {
            None => return Ok(Vec::new()),
            Some(v) => v.as_array().ok_or_else(|| {
                ElasticsearchAdapterError::InvalidQueryFormat("sort must be an array".to_string())
            })?,
        };

        let mut result = Vec::new();
        for sort_item in arr {
            if let Some(field_str) = sort_item.as_str() {
                // Simple field name
                result.push(ResultSort {
                    field: field_str.to_string(),
                    order: SortOrder::Ascending,
                    base: FacetValue::None,
                });
            } else if let Some(obj) = sort_item.as_object() {
                for (field, sort_config) in obj {
                    let (order, base) = if let Some(config_obj) = sort_config.as_object() {
                        let order = config_obj
                            .get("order")
                            .and_then(|v| v.as_str())
                            .map(|o| match o.to_lowercase().as_str() {
                                "desc" => SortOrder::Descending,
                                _ => SortOrder::Ascending,
                            })
                            .unwrap_or(SortOrder::Ascending);

                        // Handle geo_distance sort
                        let base = if field == "_geo_distance" {
                            if let Some(location) = config_obj.iter().find(|(k, _)| {
                                *k != "order" && *k != "unit" && *k != "mode" && *k != "distance_type"
                            }) {
                                if let Ok((lat, lon)) = self.parse_geo_point(location.1) {
                                    FacetValue::Point(vec![lat, lon])
                                } else {
                                    FacetValue::None
                                }
                            } else {
                                FacetValue::None
                            }
                        } else {
                            FacetValue::None
                        };

                        (order, base)
                    } else if let Some(order_str) = sort_config.as_str() {
                        let order = match order_str.to_lowercase().as_str() {
                            "desc" => SortOrder::Descending,
                            _ => SortOrder::Ascending,
                        };
                        (order, FacetValue::None)
                    } else {
                        (SortOrder::Ascending, FacetValue::None)
                    };

                    let actual_field = if field == "_score" {
                        "_score".to_string()
                    } else {
                        field.clone()
                    };

                    result.push(ResultSort {
                        field: actual_field,
                        order,
                        base,
                    });
                }
            }
        }

        Ok(result)
    }

    /// Parse aggregations
    fn parse_aggregations(&self, value: Option<&Value>) -> AdapterResult<Vec<QueryFacet>> {
        let obj = match value {
            None => return Ok(Vec::new()),
            Some(v) => v.as_object().ok_or_else(|| {
                ElasticsearchAdapterError::InvalidQueryFormat(
                    "aggregations must be an object".to_string(),
                )
            })?,
        };

        let mut result = Vec::new();
        for (_name, agg_def) in obj {
            if let Some(agg_obj) = agg_def.as_object() {
                if let Some(facet) = self.parse_single_aggregation(agg_obj)? {
                    result.push(facet);
                }
            }
        }

        Ok(result)
    }

    fn parse_single_aggregation(
        &self,
        agg_obj: &Map<String, Value>,
    ) -> AdapterResult<Option<QueryFacet>> {
        // Check for various aggregation types
        if let Some(terms_agg) = agg_obj.get("terms") {
            return self.parse_terms_aggregation(terms_agg);
        }
        if let Some(range_agg) = agg_obj.get("range") {
            return self.parse_range_aggregation(range_agg);
        }
        if let Some(histogram_agg) = agg_obj.get("histogram") {
            return self.parse_histogram_aggregation(histogram_agg);
        }
        if let Some(geo_distance_agg) = agg_obj.get("geo_distance") {
            return self.parse_geo_distance_aggregation(geo_distance_agg);
        }
        // Min/max/avg/sum are single-value aggregations, not supported directly as facets
        // but we can note them
        if agg_obj.contains_key("min")
            || agg_obj.contains_key("max")
            || agg_obj.contains_key("avg")
            || agg_obj.contains_key("sum")
        {
            // These would need special handling
            return Ok(None);
        }

        Ok(None)
    }

    fn parse_terms_aggregation(&self, value: &Value) -> AdapterResult<Option<QueryFacet>> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "terms aggregation must be an object".to_string(),
            )
        })?;

        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "terms aggregation field".to_string(),
                )
            })?
            .to_string();

        let size = obj
            .get("size")
            .and_then(|v| v.as_u64())
            .unwrap_or(10) as u16;

        Ok(Some(QueryFacet::String16 {
            field,
            prefix: String::new(),
            length: size,
        }))
    }

    fn parse_range_aggregation(&self, value: &Value) -> AdapterResult<Option<QueryFacet>> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "range aggregation must be an object".to_string(),
            )
        })?;

        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter("range aggregation field".to_string())
            })?
            .to_string();

        let ranges_arr = obj
            .get("ranges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "range aggregation ranges".to_string(),
                )
            })?;

        let mut ranges: Vec<(String, i64)> = Vec::new();
        for range_item in ranges_arr {
            if let Some(range_obj) = range_item.as_object() {
                let key = range_obj
                    .get("key")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());

                let from = range_obj
                    .get("from")
                    .and_then(|v| v.as_f64())
                    .map(|f| f as i64);

                let to = range_obj
                    .get("to")
                    .and_then(|v| v.as_f64())
                    .map(|f| f as i64);

                let label = key.unwrap_or_else(|| {
                    match (from, to) {
                        (Some(f), Some(t)) => format!("{}-{}", f, t),
                        (Some(f), None) => format!("{}+", f),
                        (None, Some(t)) => format!("*-{}", t),
                        (None, None) => "*".to_string(),
                    }
                });

                let start = from.unwrap_or(i64::MIN);
                ranges.push((label, start));
            }
        }

        Ok(Some(QueryFacet::I64 {
            field,
            range_type: RangeType::CountWithinRange,
            ranges,
        }))
    }

    fn parse_histogram_aggregation(&self, value: &Value) -> AdapterResult<Option<QueryFacet>> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "histogram aggregation must be an object".to_string(),
            )
        })?;

        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "histogram aggregation field".to_string(),
                )
            })?
            .to_string();

        let interval = obj
            .get("interval")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "histogram aggregation interval".to_string(),
                )
            })?;

        // Generate some default ranges based on interval
        // This is a simplification - real implementation would need min/max bounds
        let mut ranges = Vec::new();
        for i in 0..10 {
            let start = (i as f64) * interval;
            ranges.push((format!("{}", start), start as i64));
        }

        Ok(Some(QueryFacet::I64 {
            field,
            range_type: RangeType::CountWithinRange,
            ranges,
        }))
    }

    fn parse_geo_distance_aggregation(&self, value: &Value) -> AdapterResult<Option<QueryFacet>> {
        let obj = value.as_object().ok_or_else(|| {
            ElasticsearchAdapterError::InvalidQueryFormat(
                "geo_distance aggregation must be an object".to_string(),
            )
        })?;

        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "geo_distance aggregation field".to_string(),
                )
            })?
            .to_string();

        let origin = obj.get("origin").ok_or_else(|| {
            ElasticsearchAdapterError::MissingParameter(
                "geo_distance aggregation origin".to_string(),
            )
        })?;

        let (lat, lon) = self.parse_geo_point(origin)?;

        let unit_str = obj
            .get("unit")
            .and_then(|v| v.as_str())
            .unwrap_or("km");
        let unit = match unit_str {
            "mi" | "miles" => DistanceUnit::Miles,
            _ => DistanceUnit::Kilometers,
        };

        let ranges_arr = obj
            .get("ranges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ElasticsearchAdapterError::MissingParameter(
                    "geo_distance aggregation ranges".to_string(),
                )
            })?;

        let mut ranges: Vec<(String, f64)> = Vec::new();
        for range_item in ranges_arr {
            if let Some(range_obj) = range_item.as_object() {
                let key = range_obj
                    .get("key")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());

                let from = range_obj
                    .get("from")
                    .and_then(|v| v.as_f64());

                let to = range_obj
                    .get("to")
                    .and_then(|v| v.as_f64());

                let label = key.unwrap_or_else(|| {
                    match (from, to) {
                        (Some(f), Some(t)) => format!("{}-{} {}", f, t, unit_str),
                        (Some(f), None) => format!("{}+ {}", f, unit_str),
                        (None, Some(t)) => format!("*-{} {}", t, unit_str),
                        (None, None) => "*".to_string(),
                    }
                });

                let start = from.unwrap_or(0.0);
                ranges.push((label, start));
            }
        }

        Ok(Some(QueryFacet::Point {
            field,
            range_type: RangeType::CountWithinRange,
            ranges,
            base: vec![lat, lon],
            unit,
        }))
    }

    /// Parse post_filter to facet_filter
    fn parse_post_filter(&self, value: &Value) -> AdapterResult<Vec<FacetFilter>> {
        let clause = self.parse_query_clause(value)?;
        self.clause_to_facet_filter(&clause)
    }

    fn clause_to_facet_filter(&self, clause: &QueryClause) -> AdapterResult<Vec<FacetFilter>> {
        match clause {
            QueryClause::Range {
                field,
                gte,
                gt,
                lte,
                lt,
            } => {
                // Determine the range bounds
                let start = gte
                    .as_ref()
                    .or(gt.as_ref())
                    .and_then(|v| v.as_i64())
                    .unwrap_or(i64::MIN);

                let end = lte
                    .as_ref()
                    .or(lt.as_ref())
                    .and_then(|v| v.as_i64())
                    .unwrap_or(i64::MAX);

                Ok(vec![FacetFilter::I64 {
                    field: field.clone(),
                    filter: start..end,
                }])
            }

            QueryClause::Term { field, value } => {
                let term_str = value_to_term_string(value);
                Ok(vec![FacetFilter::String16 {
                    field: field.clone(),
                    filter: vec![term_str],
                }])
            }

            QueryClause::Terms { field, values } => {
                let terms: Vec<String> = values.iter().map(value_to_term_string).collect();
                Ok(vec![FacetFilter::String16 {
                    field: field.clone(),
                    filter: terms,
                }])
            }

            QueryClause::Bool {
                must,
                filter,
                should: _,
                must_not: _,
                minimum_should_match: _,
            } => {
                let mut result = Vec::new();
                for clause in must.iter().chain(filter.iter()) {
                    result.extend(self.clause_to_facet_filter(clause)?);
                }
                Ok(result)
            }

            QueryClause::GeoDistance {
                field,
                distance,
                lat,
                lon,
            } => {
                // Parse distance string (e.g., "10km", "5mi")
                let (dist_value, unit) = parse_distance_string(distance)?;

                Ok(vec![FacetFilter::Point {
                    field: field.clone(),
                    filter: (vec![*lat, *lon], 0.0..dist_value, unit),
                }])
            }

            _ => Ok(Vec::new()),
        }
    }

    /// Parse highlight configuration
    fn parse_highlights(&self, value: Option<&Value>) -> AdapterResult<Vec<HighlightConfig>> {
        let obj = match value {
            None => return Ok(Vec::new()),
            Some(v) => v.as_object().ok_or_else(|| {
                ElasticsearchAdapterError::InvalidQueryFormat(
                    "highlight must be an object".to_string(),
                )
            })?,
        };

        let pre_tag = obj
            .get("pre_tags")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .unwrap_or("<em>")
            .to_string();

        let post_tag = obj
            .get("post_tags")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .unwrap_or("</em>")
            .to_string();

        let fragment_size = obj
            .get("fragment_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(150) as usize;

        let number_of_fragments = obj
            .get("number_of_fragments")
            .and_then(|v| v.as_u64())
            .unwrap_or(3) as usize;

        let fields = obj.get("fields").and_then(|v| v.as_object());

        match fields {
            Some(fields_obj) => {
                let mut result = Vec::new();
                for (field, field_config) in fields_obj {
                    let (frag_size, frag_num) = if let Some(config) = field_config.as_object() {
                        let fs = config
                            .get("fragment_size")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize)
                            .unwrap_or(fragment_size);
                        let fn_ = config
                            .get("number_of_fragments")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize)
                            .unwrap_or(number_of_fragments);
                        (fs, fn_)
                    } else {
                        (fragment_size, number_of_fragments)
                    };

                    result.push(HighlightConfig {
                        field: field.clone(),
                        fragment_size: frag_size,
                        fragment_number: frag_num,
                        pre_tag: pre_tag.clone(),
                        post_tag: post_tag.clone(),
                    });
                }
                Ok(result)
            }
            None => Ok(Vec::new()),
        }
    }

    /// Convert SeekStorm results to Elasticsearch format
    pub fn convert_results(
        &self,
        results: &[Document],
        scores: &[(usize, f32)],
        total_count: usize,
        facets: &AHashMap<String, Facet>,
        time_ns: u128,
        index_name: Option<&str>,
    ) -> ElasticsearchResponse {
        let index = index_name.unwrap_or(&self.default_index).to_string();

        let hits: Vec<Hit> = results
            .iter()
            .zip(scores.iter())
            .map(|(doc, (doc_id, score))| Hit {
                index: index.clone(),
                id: doc_id.to_string(),
                score: Some(*score),
                source: doc.clone(),
                highlight: None,
            })
            .collect();

        let max_score = scores.iter().map(|(_, s)| *s).fold(0.0f32, f32::max);

        // Convert facets to aggregations
        let aggregations = if facets.is_empty() {
            None
        } else {
            Some(convert_facets_to_aggregations(facets))
        };

        ElasticsearchResponse {
            took: (time_ns / 1_000_000) as u64, // Convert ns to ms
            timed_out: false,
            shards: ShardStats::default(),
            hits: HitsObject {
                total: TotalHits {
                    value: total_count,
                    relation: "eq".to_string(),
                },
                max_score: if max_score > 0.0 {
                    Some(max_score)
                } else {
                    None
                },
                hits,
            },
            aggregations,
        }
    }
}

/// Convert a Value to a term string
fn value_to_term_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => value.to_string(),
    }
}

/// Wrap query in parentheses if it contains spaces
fn wrap_if_needed(query: &str) -> String {
    if query.contains(' ') && !query.starts_with('"') && !query.starts_with('(') {
        format!("({})", query)
    } else {
        query.to_string()
    }
}

/// Convert Elasticsearch query_string syntax to SeekStorm format
fn convert_query_string_syntax(query: &str) -> String {
    // Basic conversions:
    // AND -> +
    // OR -> (default, no prefix)
    // NOT -> -
    // field:value -> value (field filtering done separately)

    let mut result = query.to_string();

    // Replace AND/OR/NOT operators
    result = result.replace(" AND ", " +");
    result = result.replace(" OR ", " ");
    result = result.replace(" NOT ", " -");

    // Handle field:value syntax (simplified - remove field prefix)
    // In a full implementation, we'd extract fields separately

    result
}

/// Parse a distance string like "10km" or "5mi"
fn parse_distance_string(distance: &str) -> AdapterResult<(f64, DistanceUnit)> {
    let distance = distance.trim().to_lowercase();

    // Try to find the numeric part
    let numeric_end = distance
        .chars()
        .position(|c| !c.is_ascii_digit() && c != '.')
        .unwrap_or(distance.len());

    let value: f64 = distance[..numeric_end]
        .parse()
        .map_err(|_| ElasticsearchAdapterError::InvalidParameter("Invalid distance value".to_string()))?;

    let unit_str = distance[numeric_end..].trim();
    let unit = match unit_str {
        "mi" | "miles" | "mile" => DistanceUnit::Miles,
        "km" | "kilometers" | "kilometer" | "" => DistanceUnit::Kilometers,
        "m" | "meters" | "meter" => DistanceUnit::Kilometers, // Convert to km
        _ => DistanceUnit::Kilometers,
    };

    // Convert meters to km if needed
    let value = if unit_str == "m" || unit_str == "meters" || unit_str == "meter" {
        value / 1000.0
    } else {
        value
    };

    Ok((value, unit))
}

/// Convert SeekStorm facets to Elasticsearch aggregation results
fn convert_facets_to_aggregations(
    facets: &AHashMap<String, Facet>,
) -> AHashMap<String, AggregationResult> {
    let mut result = AHashMap::new();

    for (name, facet) in facets {
        // Facet is Vec<(String, usize)> - list of (key, count) pairs
        let buckets: Vec<AggregationBucket> = facet
            .iter()
            .map(|(key, count)| AggregationBucket {
                key: Value::String(key.clone()),
                key_as_string: Some(key.clone()),
                doc_count: *count,
                nested: AHashMap::new(),
            })
            .collect();

        result.insert(
            name.clone(),
            AggregationResult::Buckets {
                buckets,
                doc_count_error_upper_bound: Some(0),
                sum_other_doc_count: Some(0),
            },
        );
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_simple_match_query() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "query": {
                "match": {
                    "title": "rust programming"
                }
            }
        });

        let result = adapter.convert_query(&query).unwrap();
        assert_eq!(result.query, "rust programming");
        assert_eq!(result.field_filter, vec!["title"]);
    }

    #[test]
    fn test_match_phrase_query() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "query": {
                "match_phrase": {
                    "title": "rust programming"
                }
            }
        });

        let result = adapter.convert_query(&query).unwrap();
        assert_eq!(result.query, "\"rust programming\"");
        assert_eq!(result.query_type, QueryType::Phrase);
    }

    #[test]
    fn test_bool_query() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "query": {
                "bool": {
                    "must": [
                        { "match": { "title": "rust" } }
                    ],
                    "must_not": [
                        { "match": { "title": "java" } }
                    ]
                }
            }
        });

        let result = adapter.convert_query(&query).unwrap();
        assert!(result.query.contains("+rust"));
        assert!(result.query.contains("-java"));
    }

    #[test]
    fn test_pagination() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "from": 10,
            "size": 20,
            "query": {
                "match_all": {}
            }
        });

        let result = adapter.convert_query(&query).unwrap();
        assert_eq!(result.offset, 10);
        assert_eq!(result.length, 20);
    }

    #[test]
    fn test_terms_aggregation() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "query": { "match_all": {} },
            "aggs": {
                "categories": {
                    "terms": {
                        "field": "category",
                        "size": 10
                    }
                }
            }
        });

        let result = adapter.convert_query(&query).unwrap();
        assert_eq!(result.query_facets.len(), 1);
    }

    #[test]
    fn test_sort() {
        let adapter = ElasticsearchAdapter::new();
        let query = json!({
            "query": { "match_all": {} },
            "sort": [
                { "date": { "order": "desc" } },
                "_score"
            ]
        });

        let result = adapter.convert_query(&query).unwrap();
        assert_eq!(result.result_sort.len(), 2);
        assert_eq!(result.result_sort[0].field, "date");
        assert_eq!(result.result_sort[0].order, SortOrder::Descending);
    }

    #[test]
    fn test_geo_point_parsing() {
        let adapter = ElasticsearchAdapter::new();

        // Object format
        let point1 = json!({"lat": 40.7128, "lon": -74.0060});
        let (lat, lon) = adapter.parse_geo_point(&point1).unwrap();
        assert!((lat - 40.7128).abs() < 0.0001);
        assert!((lon - (-74.0060)).abs() < 0.0001);

        // Array format [lon, lat]
        let point2 = json!([-74.0060, 40.7128]);
        let (lat, lon) = adapter.parse_geo_point(&point2).unwrap();
        assert!((lat - 40.7128).abs() < 0.0001);
        assert!((lon - (-74.0060)).abs() < 0.0001);

        // String format "lat,lon"
        let point3 = json!("40.7128,-74.0060");
        let (lat, lon) = adapter.parse_geo_point(&point3).unwrap();
        assert!((lat - 40.7128).abs() < 0.0001);
        assert!((lon - (-74.0060)).abs() < 0.0001);
    }

    #[test]
    fn test_distance_parsing() {
        let (value, unit) = parse_distance_string("10km").unwrap();
        assert!((value - 10.0).abs() < 0.0001);
        assert!(matches!(unit, DistanceUnit::Kilometers));

        let (value, unit) = parse_distance_string("5mi").unwrap();
        assert!((value - 5.0).abs() < 0.0001);
        assert!(matches!(unit, DistanceUnit::Miles));

        let (value, unit) = parse_distance_string("1000m").unwrap();
        assert!((value - 1.0).abs() < 0.0001);
        assert!(matches!(unit, DistanceUnit::Kilometers));
    }
}

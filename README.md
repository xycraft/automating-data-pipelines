# automating data pipelines (github actions)

This repository demonstrates a simple ETL pipeline, using the activity annotation in Nymeria egocentric dataset.

- **Extract**: Download annotation data from https://explorer.projectaria.com/nymeria.  
  This example uses only `narration_activity_summarization_csv`. 
  
  A JSON file specifying download URLs and SHA1 checksums for annotation assets. 
  The file is not included in the repository and must be added before running the pipeline.

- **Transform**: Parse annotation files, add derived features and quality checks, and write Parquet datasets with summary statistics.

- **Load**: Write a `manifest.json` containing artifact metadata and content hashes.

- **Cluster**: Discover activity patterns using verb-centric representations (unsupervised).

### Outputs
- **Processed dataset**
  - `data/processed/nymeria_narration_activity.parquet`  
    Normalized narration annotations with derived features and quality checks.

- **Clustering results**
  - `models/clustered_by_verbs.parquet` – narration segments with cluster IDs and labels  
  - `models/verb_cluster_summary.csv` – cluster-level summaries and example narrations

- **Visualizations**
  - `models/verb_umap_clusters.png` – UMAP visualization of verb-based activity clusters

- **Metadata**
  - `models/manifest.json` – artifact metadata and content hashes (for reproducibility)

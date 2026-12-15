# TSOTSAGraph Qdrant Indexation

Independent `uv` module for building the reproducible semantic index used by
the TSOTSAGraph RAG experiments. The immutable RDF release remains the source of
truth; Qdrant stores embeddings, retrieval text, and lightweight RDF metadata.

## Frozen Input

| Field | Value |
|---|---|
| Release | `v2.1.0` |
| Graph | `download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl` |
| Graph SHA-256 | `23a0af9ba8a849a4349e417aa64e3a4f781b7babeb4831bd15d36ec8dd4ea0d8` |
| Qdrant collection | `tsotsa-food-kg-v2-1-0` |
| Embedding model | `intfloat/multilingual-e5-large` |
| Model revision | `3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3` |
| Dimension | 1024 |
| Distance | Cosine |

Every extraction and index run verifies the graph version, byte size, and
checksum against the release manifest before parsing RDF.

## Setup

Run commands from this directory:

```bash
cp .env.example .env
uv sync
```

Start Qdrant with Podman on the GPU server:

```bash
podman volume create tsotsa-qdrant-v2-1-0
podman run --detach \
  --name tsotsa-qdrant \
  --restart unless-stopped \
  --publish 127.0.0.1:6333:6333 \
  --publish 127.0.0.1:6334:6334 \
  --volume tsotsa-qdrant-v2-1-0:/qdrant/storage \
  docker.io/qdrant/qdrant:v1.19.1
```

For subsequent sessions, an existing stopped container only needs:

```bash
podman start tsotsa-qdrant
```

On a machine with a Compose provider, the equivalent command is:

```bash
podman compose up -d
# or: docker compose up -d
```

The named volume is release-specific and keeps Qdrant data independently of
the container lifecycle. Do not reuse it for a later TSOTSAGraph release.

Qdrant is bound to the local machine only:

- REST API: `http://127.0.0.1:6333`
- dashboard: `http://127.0.0.1:6333/dashboard`
- gRPC: `127.0.0.1:6334`

## Reproducible Workflow

Inspect the resolved configuration and graph population:

```bash
uv run python main.py config
uv run python main.py stats
```

Export the canonical embedding records without modifying Qdrant:

```bash
uv run python main.py extract \
  --output data/index_records.jsonl
```

Preview created, updated, unchanged, and deleted records:

```bash
uv run python main.py index --dry-run
```

Build embeddings and synchronize the versioned collection:

```bash
uv run python main.py index \
  --write-records data/index_records.jsonl
```

The command embeds only created and updated records, deletes points absent from
the current complete extract, and writes the local content-hash manifest only
after Qdrant synchronization succeeds. Progress is printed after every batch.

Inspect and query the index:

```bash
uv run python main.py qdrant-stats
uv run python main.py search "What nutrients are reported for Eru fufu?" --top-k 5
```

Create an archival collection snapshot after a successful full index run:

```bash
uv run python main.py qdrant-snapshot
```

## Indexed Records

The frozen `v2.1.0` release produces 10,610 stable retrieval points:

| Record kind | Points |
|---|---:|
| Food sections | 9,422 |
| Ingredients | 846 |
| Nutritional components | 273 |
| Classes | 29 |
| Predicates | 40 |

Each of the 1,834 foods has a `profile` point. Non-empty relations produce
additional focused points instead of one oversized document:

| Food section | Points | Indexed evidence |
|---|---:|---|
| `profile` | 1,834 | preferred name, aliases, classes, description, ORKG id |
| `nutrition` | 2,722 | component names, exact values, units, sample or basis |
| `ingredients` | 1,397 | structured common names and USDA ingredient text |
| `geography` | 1,635 | linked geographic areas |
| `provenance` | 1,834 | source labels and immutable source IRIs |

Long nutrition profiles are partitioned into deterministic chunks of at most
about 1,200 characters so the embedding model does not silently truncate
late-position components. The preferred food name comes from curated name properties before falling back
to `rdfs:label`. This keeps curation identifiers such as `Eru fufu01` in the
payload while embedding the natural name `Eru fufu`.

Every Qdrant payload includes:

- `vector_id`, RDF IRI, label, aliases, and classes;
- record kind and content hash;
- embedding model and pinned revision;
- graph release and SHA-256 checksum;
- the exact text supplied to the embedding model.

Fact-bearing food sections additionally retain their RDF evidence identifiers:
`component_iris`, `quantity_iris`, `ingredient_iris`,
`geographical_area_iris`, and `source_iris`. These fields support evidence
Recall@k evaluation independently from food-name retrieval.

Qdrant point IDs are deterministic UUIDv5 values derived from application IDs
such as `food:R715068:nutrition`. All sections retain the original `food_iri`,
while the application ID remains present in the payload for inspection and
synchronization.

## Updating the Graph

A new graph release must use a new collection name. Do not overwrite the
`v2.1.0` collection with data from another graph version. Update the release
paths and collection name, regenerate the records, run the dry-run diff, index
the complete release, and archive a new snapshot.

## Configuration

| Variable | Default |
|---|---|
| `INDEXATION_RELEASE_VERSION` | `v2.1.0` |
| `INDEXATION_GRAPH_FILE` | linked `v2.1.0` Turtle release |
| `INDEXATION_RELEASE_MANIFEST_FILE` | release manifest |
| `INDEXATION_MANIFEST_FILE` | `data/qdrant_indexation_manifest.json` |
| `QDRANT_URL` | `http://127.0.0.1:6333` |
| `QDRANT_COLLECTION` | `tsotsa-food-kg-v2-1-0` |
| `QDRANT_DISTANCE` | `cosine` |
| `QDRANT_INDEXING_THRESHOLD` | `1000` |
| `INDEXATION_EMBEDDING_MODEL` | `intfloat/multilingual-e5-large` |
| `INDEXATION_EMBEDDING_REVISION` | pinned commit shown above |
| `INDEXATION_EMBEDDING_DIMENSION` | `1024` |
| `INDEXATION_EMBEDDING_DEVICE` | automatic, or `cuda` on the GPU server |
| `INDEXATION_UPSERT_BATCH_SIZE` | `100` |
| `INDEXATION_QUERY_TOP_K` | `10` |

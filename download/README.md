# TSOTSAGraph Download Module

A [FastAPI](https://fastapi.tiangolo.com/) service for downloading the TSOTSAGraph Food Knowledge Graph from the Open Research Knowledge Graph (ORKG) triplestore. The service exports the graph in RDF serializations that can be opened in tools such as Protege or reused by semantic web applications.

The generated graph preserves:

- the class hierarchy rooted at `Food` and `Food component`;
- food resources and their relevant linked resources;
- food component values, numeric values, units, and unit labels;
- original ORKG URIs, so exported resources can still link back to ORKG;
- incoming article/dataset links that establish the origin of contributions;
- readable labels for classes and predicates used in the dump.

## Prerequisites

- **Python 3.14+** - the project includes a `.python-version` file for tool compatibility.
- **[uv](https://docs.astral.sh/uv/)** - used as the package manager, build system, and script runner.
- **Network access to ORKG** - the download route queries the ORKG SPARQL endpoint.

## Quick Start

Run commands from the `download` directory.

```bash
# Install all dependencies
uv sync

# Start the API server
uv run python main.py
```

By default, the API starts on:

```text
http://localhost:8003
```

Interactive API documentation is available at:

```text
http://localhost:8003/docs
```

## Configuration

Runtime configuration is done through environment variables. A `.env` file in the module directory is automatically loaded on startup via `python-dotenv`.

| Variable | Description | Default | Valid Values |
|---|---|---|---|
| `API_SERVER_NAME` | FastAPI application name | `Tsotsa Graph Download API` | Any string |
| `SERVER_VERSION` | API version exposed in OpenAPI | `0.1.0` | Any version string |
| `API_HOST` | Bind address | `0.0.0.0` | Any valid host/IP |
| `API_PORT` | Port number | `8003` | Any valid port |
| `ORKG_SPARQL_ENDPOINT` | ORKG SPARQL endpoint used for export queries | `https://orkg.org/triplestore` | Any valid SPARQL endpoint URL |
| `API_HEADER` | Default SPARQL result accept header | `application/sparql-results+json` | Any valid HTTP `Accept` value |

## Running the API

```bash
uv run python main.py
```

The application exposes:

- `/docs` - Swagger UI
- `/openapi.json` - OpenAPI specification
- `/data` - static access to generated graph files
- `/graphs/tsotsa/download` - TSOTSAGraph download endpoint
- `/graphs/tsotsa/source/download` - source-only ORKG download endpoint
- `POST /graphs/tsotsa/releases` - immutable release creation endpoint
- `/graphs/tsotsa/releases/{version}/manifest` - release manifest endpoint
- `/graphs/tsotsa/releases/{version}/stats` - release statistics endpoint
- `POST /graphs/tsotsa/foods/stats` - uploaded RDF food category statistics endpoint
- `POST /graphs/tsotsa/stats` - uploaded RDF graph statistics endpoint

## Immutable Releases

The download endpoint always regenerates a graph from the live ORKG triplestore.
For reproducible publication artifacts, use the release command instead:

```bash
uv run python release.py --version 1.0.0
```

If the live ORKG triplestore does not expose the exported food resources, or if
you already validated a local snapshot, build the release from that snapshot:

```bash
uv run python release.py --version 1.0.0 --snapshot-file data/food_graph.ttl
```

When the frozen snapshot predates incoming-source export, retrieve only the
article/dataset links for its existing food IRIs and freeze that supplement:

```bash
uv run python retrieve.py \
  --provenance-for data/food_graph.ttl \
  --output data/food_graph.provenance.orkg.ttl
```

The command does not retrieve new food resources. Include the resulting file
when building the release:

```bash
uv run python release.py \
  --version 1.0.0 \
  --snapshot-file data/food_graph.ttl \
  --provenance-file data/food_graph.provenance.orkg.ttl
```

To include reviewed links produced by the `alignment` module:

```bash
uv run python release.py \
  --version 1.0.0 \
  --snapshot-file data/food_graph.ttl \
  --provenance-file data/food_graph.provenance.orkg.ttl \
  --mappings-dir ../alignment/mappings
```

To preserve the FAO table-row association between food, component, value,
unit, and geographical area, provide the frozen grouped JSON inputs used by
the importer:

```bash
uv run python release.py \
  --version 2.2.0 \
  --snapshot-file data/food_graph_2026-09-15.ttl \
  --mappings-dir ../alignment/mappings \
  --fao-source-dir ../importer_tool/data/food_group
```

This adds deterministic `FoodCompositionObservation` individuals while keeping
the source-only ORKG snapshot unchanged. The release archives the JSON inputs,
records their checksums, and aborts if an existing graph value or geographical
area cannot be linked unambiguously. Source components absent from ORKG are not
silently inserted: they are counted in the manifest for upstream correction.
In the current FAO snapshot, all 1,028 rows map to 1,026 ORKG foods; the
observation layer preserves the three country-specific rows sharing the
fortified-flour food resource.

By default, a release generates only the archived input, cleaned source layer,
optional provenance and mapping snapshots, final Turtle graph, stats, manifest,
and checksums. To generate every
RDF serialization:

```bash
uv run python release.py \
  --version 1.0.0 \
  --snapshot-file data/food_graph.ttl \
  --provenance-file data/food_graph.provenance.orkg.ttl \
  --mappings-dir ../alignment/mappings \
  --all
```

The command creates an immutable release folder:

```text
releases/v1.0.0/
```

Each release is generated from one RDF snapshot. The other RDF serializations,
statistics, manifest, and checksums are derived from that same local graph so the
published files describe the same data state. A release is rejected if the
snapshot contains no selected food resources or no ORKG source assertions.

Release artifacts include:

- byte-for-byte input snapshot copied under `inputs/`, when provided;
- cleaned source-only ORKG Turtle layer, named `*.source.orkg.ttl`;
- frozen incoming-source supplement copied under `provenance/`, when provided;
- reviewed mapping RDF files copied under `mappings/`, when provided;
- Turtle final graph by default;
- N-Triples, RDF/XML, OWL/RDF XML, and JSON-LD serializations when `--all` is passed;
- `stats.json`;
- `manifest.json`;
- `SHA256SUMS`.

`stats.json` reports the source layer and final layer separately. The `layers`
section counts ORKG source triples, generated triples, rewritten source triples,
template constraints, local TSOTSA constraints, normalization, entity
provenance, and reviewed mapping triples.

If a release directory already exists, the command fails instead of overwriting it.

## Download Endpoint

```http
GET /graphs/tsotsa/download
```

The endpoint accepts a `format` query parameter. In the FastAPI Swagger UI, this parameter is displayed as a select field, allowing the user to choose the RDF serialization before downloading the graph.

Supported values:

| Format | File Extension | Notes |
|---|---|---|
| `ttl` | `.ttl` | Turtle-compatible RDF using full ORKG URIs |
| `turtle` | `.ttl` | Alias for Turtle output |
| `nt` | `.nt` | N-Triples |
| `rdf` | `.rdf` | RDF/XML |
| `rdfxml` | `.rdf` | RDF/XML |
| `xml` | `.xml` | RDF/XML |
| `owl` | `.owl` | OWL/RDF XML serialization |
| `jsonld` | `.jsonld` | JSON-LD |

Example direct request:

```bash
curl -L "http://localhost:8003/graphs/tsotsa/download?format=ttl" \
  -o data/tsotsa_graph.ttl
```

The route regenerates the file on each call so the downloaded graph reflects the current ORKG triplestore state. The export fails if ORKG returns no selected food resources, to avoid serving a schema-only graph.

To export only the ORKG source subgraph, without TSOTSA metadata, SHACL shapes,
domain/range axioms, or local OWL constraints:

```bash
uv run python retrieve.py --format ttl --source-only --output data/food_graph.source.orkg.ttl
```

The same source-only export is available via the API:

```bash
curl -L "http://localhost:8003/graphs/tsotsa/source/download?format=ttl" \
  -o data/food_graph.source.orkg.ttl
```

To preserve a dated snapshot on the API server instead of overwriting the
default source file, provide a safe file name. The file is always written
inside `download/data`, and its extension follows the selected format:

```bash
curl -L "http://localhost:8003/graphs/tsotsa/source/download?format=ttl&filename=food_graph_2026-09-15.source.orkg.ttl" \
  -o data/food_graph_2026-09-15.source.orkg.ttl
```

The same `filename` parameter is supported by `/graphs/tsotsa/download` for
the enriched export. Omitting it keeps the existing default names and therefore
overwrites the corresponding default server-side file.

## Release API

Create an immutable release from live ORKG:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/releases?version=2.0.0"
```

Create an immutable release from an existing local snapshot:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/releases?version=2.0.0&snapshot_file=data/food_graph.ttl"
```

Create an immutable release with frozen provenance and reviewed mappings:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/releases?version=2.1.0&snapshot_file=data/food_graph.ttl&provenance_file=data/food_graph.provenance.orkg.ttl&mappings_dir=../alignment/mappings"
```

Generate every RDF serialization through the API:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/releases?version=2.1.0&snapshot_file=data/food_graph.ttl&provenance_file=data/food_graph.provenance.orkg.ttl&mappings_dir=../alignment/mappings&all_formats=true"
```

Read release metadata:

```bash
curl "http://localhost:8003/graphs/tsotsa/releases/2.0.0/manifest"
curl "http://localhost:8003/graphs/tsotsa/releases/2.0.0/stats"
```

## Analysis Endpoints

### Food Statistics

```http
POST /graphs/tsotsa/foods/stats
```

This route exposes a `graph_file` upload field in Swagger UI. It lets the user
download a graph file, upload it back to the API, and compute food statistics on
that exact file.

```text
ttl, turtle, nt, rdf, rdfxml, xml, owl, jsonld
```

Example direct request:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/foods/stats?format=ttl" \
  -F "graph_file=@data/food_graph.ttl"
```

Example response:

```json
{
  "food_entities": {
    "food_resources": 1865,
    "ingredient_resources": 2236,
    "unique_ingredient_labels": 848,
    "all_rdf_resources": 78320,
    "categories": {
      "beverage": 24,
      "fruit": 82,
      "vegetable": 293,
      "ingredient_resources": 2236,
      "unique_ingredient_labels": 848,
      "processed_and_prepared_food": 1466
    },
    "source": {
      "usda_food": 194,
      "fao_west_africa_food": 1026,
      "with_geographical_area": 1658,
      "without_explicit_source_or_region": 12
    }
  },
  "food_components": {
    "total": 273
  },
  "food_ingredients": {
    "total": 848
  },
  "metadata": {
    "file": "food_graph.ttl",
    "format": "ttl",
    "execution_time_seconds": 15.7
  }
}
```

### Uploaded Graph Statistics

```http
POST /graphs/tsotsa/stats
```

This route exposes a `graph_file` upload field in Swagger UI. It lets the user download a graph file, upload it back to the API, and compute statistics on that exact file.

The `format` query parameter selects the RDF serialization of the uploaded graph:

```text
ttl, turtle, nt, rdf, rdfxml, xml, owl, jsonld
```

Example direct request:

```bash
curl -X POST "http://localhost:8003/graphs/tsotsa/stats?format=ttl" \
  -F "graph_file=@data/food_graph.ttl"
```

Example response:

```json
{
  "rdf_triples": 551681,
  "triple_origin": {
    "source_assertions": 395047,
    "generated_owl_declarations": 78320,
    "generated_labels": 78314,
    "generated_domain_range_axioms": 0,
    "generated_template_constraints": 0,
    "generated_local_constraints": 0,
    "generated_metadata": 0,
    "total_exported_triples": 551681
  },
  "rdf_subjects": 78315,
  "rdf_predicates": 41,
  "rdf_objects": 159215,
  "declared_classes": 46,
  "declared_object_properties": 25,
  "declared_data_properties": 18,
  "declared_named_individuals": 78230,
  "typed_resources": 78315,
  "rdf_type_assertions": 241379,
  "rdfs_subclass_assertions": 27,
  "file": "food_graph.ttl",
  "format": "ttl",
  "load_time_seconds": 15.7
}
```

The `rdf_triples` value corresponds to RDF graph triples after parsing, so duplicate triples in the serialized file are counted once. RDF-level counters are named explicitly because they are not the same metrics as Protege OWL entity and axiom counts.

The `triple_origin` field separates triples that come from the exported source
assertions from triples generated by the downloader for OWL/RDF usability.

New releases include generated `rdfs:domain` and `rdfs:range` axioms for key
TSOTSA food properties, so `generated_domain_range_axioms` may be greater than
zero for releases created after this change.

New exports also include generated SHACL shapes mirroring the ORKG templates for
`Food` and `Food component`, so `generated_template_constraints` may be greater
than zero for exports created after this change.

Final exports use this graph IRI:

```text
https://tsotsa.org/graph/food-kg
```

## Dump Scope

### Exported Class Hierarchy

The complete class hierarchy is exported from these roots:

- `orkgc:C34019`: `Food`
- `orkgc:C34009`: `Food component`

This includes subclasses such as:

- `Beverage`
- `Raw food`
- `Fruit`
- `Vegetable`
- `Food ingredient`
- `Nutrient`
- `Macronutrient`
- `Micronutrient`
- `Protein`
- `Fat`
- `Carbohydrate`
- `Vitamins`
- `Minerals`

Subclasses are preserved even when they do not currently have instances in the dump.

### Exported Food Resources

The API exports all resources typed with `Food` or any subclass of `Food`:

```sparql
?foodClass rdfs:subClassOf* orkgc:C34019 .
?food rdf:type ?foodClass .
```

The export also keeps dataset-oriented resources typed as `USDA` or `FAO West Africa` so that dataset-specific food resources remain part of the downloaded graph.

Resources are exported in batches of 25 URIs to avoid ORKG endpoint timeouts and partial responses.

### Linked Resource Traversal

For each selected food resource, the export keeps:

- direct triples of the selected food resource;
- triples of directly linked ORKG resources;
- triples of ORKG resources linked from those directly linked resources.

This is a bounded two-level traversal around the selected food resources. The
reported triple count is therefore the count for this export policy, not the
count of the complete ORKG triplestore.

The current traversal follows all ORKG resource links discovered on selected
resources. If the exported graph becomes too broad, this policy should be
restricted to a whitelist of relevant predicates.

### Source Provenance

Outgoing traversal alone cannot preserve provenance because ORKG articles and
datasets point *to* their contributions. The source snapshot therefore also
exports incoming `P31`, `P182001`, and `P183197` statements, together with the
source resource's type and label.

For the current corpus:

- scientific contributions are connected to their curated ORKG article by
  `P31`;
- the FAO subset originates from the *West African Food Composition Table
  2019* (ORKG paper `R708567`) and is connected to the ORKG FAO West Africa
  dataset resource `R1696184`;
- the legacy ORKG class named `USDA` contains image-label contributions
  originating from FruitVeg81, Food-101, and UEC FOOD 256; its ORKG collection
  resource is `wikidata:Q7866384`. In this corpus, that class is a historical
  grouping label and not provenance from USDA FoodData Central.

The enriched layer materializes the inverse traceability direction using
`prov:wasDerivedFrom` for foods, ingredients, and components. Image-dataset
provenance is determined from the explicit dataset suffix in the
ORKG food label or image URL. The release manifest records this corpus lineage,
the count assigned to each dataset, and any unclassified resource.

Membership in the ORKG `FAO West Africa` class is an explicit corpus rule for
membership in the *West African Food Composition Table 2019*. The enriched
layer therefore materializes `prov:wasDerivedFrom` links to ORKG dataset
`R1696184`, including when an individual contribution lacks an incoming source
edge in the current triplestore.

## Food Components

For each food resource, the dump keeps direct triples and follows linked ORKG resources to preserve useful details.

Food components are mainly represented with:

- `orkgp:P62073`: `food component`
- `orkgp:P62093`: component name
- `orkgp:P5086`: component value
- `orkgp:P45075`: `numericValue`
- `orkgp:P45076`: `unit`

The food component total reported by `/graphs/tsotsa/foods/stats` counts distinct
`orkgp:P62093` component-name values for resources typed as `Food component` or one
of its subclasses. Values are normalized case-insensitively before counting.

The food ingredient total counts distinct `orkgp:P142024` common-name values for
resources typed as `Food ingredient` or one of its subclasses. Values are also
normalized case-insensitively before counting.

Labels for used classes and predicates are added to make the ontology easier to inspect in Protege.

### Value Normalization

The archived input under `inputs/` preserves the supplied snapshot byte for
byte. In the enriched graph, a literal component value such as `"92.18 g"` is
replaced by a deterministic `Quantity Value` resource. That resource retains
the exact source literal through `rdf:value` and exposes parsed `numericValue` and `unit`
statements when parsing is unambiguous.

Bracketed values such as `"[0.2] g"` are marked `estimated`. Values such as
`"tr mcg"` or `"[tr] mcg"` are marked `trace` and are never converted to zero.
The same deterministic policy is used to turn literal local/common names into
the class-valued resources required by the ORKG Food template.

## Generated Property Schema

The release/export process adds domain and range axioms for core TSOTSA food
properties when they are needed by downstream RDF tools.

Predicates used globally with both resources and literals are declared as
`rdf:Property` and do not receive a misleading single global range. Their
class-specific expectations remain represented by SHACL shapes.

Examples:

| Property | Domain | Range |
|---|---|---|
| `orkgp:P62073` / `food component` | `orkgc:C34019` / `Food` | `orkgc:C34009` / `Food component` |
| `orkgp:P5086` / `value` | `orkgc:C34009` / `Food component` | `orkgc:C23008` / `Quantity Value` |
| `orkgp:P45076` / `unit` | `orkgc:C23008` / `Quantity Value` | `orkgc:C23009` / `Unit` |
| `orkgp:P6003` / `has ingredient` | `orkgc:C34019` / `Food` | `orkgc:C77007` / `Food ingredient` |
| `orkgp:P135009` / `geographical area` | `orkgc:C34019` / `Food` | `orkgc:C86012` / `Geographic region` |

## Generated Template Constraints

The ORKG template constraints are exported as SHACL shapes. This keeps
class-specific constraints separate from global `rdfs:domain` and `rdfs:range`
axioms.

The generated `Food` shape includes:

| Property | Expected value | Cardinality |
|---|---|---|
| `local name` | `Food` | `0..*` |
| `food type` | `Food` | `0..1` |
| `food form` | `Form` | `0..*` |
| `scientific name` | `Scientific name` | `0..1` |
| `common name` | `Food` | `0..*` |
| `has ingredient` | `Food ingredient` | `0..*` |
| `food image` | `xsd:anyURI` literal | `0..*` |
| `has description` | `Text` | `0..*` |
| `geographical area` | `Geographic region` | `0..*` |
| `food component` | `Food component` | `0..*` |
| `food group` | `Food group` | `0..*` |
| `eaten with` | `Food` | `0..*` |

The generated `Food component` shape includes:

| Property | Expected value | Cardinality |
|---|---|---|
| `method` | `Method` | `0..*` |
| `tool` | `Tool` | `0..*` |
| `food component` | `Food component` | `0..*` |
| `sample` | `Sample` | `0..*` |
| `value` | `Quantity Value` | `0..*` |

## Local Quality Constraints

The final TSOTSA graph can add local OWL constraints that are not asserted by
ORKG. These constraints are counted separately as
`generated_local_constraints`.

The final graph also normalizes illegal OWL property punning. When the same
predicate is declared as both `owl:ObjectProperty` and `owl:DatatypeProperty`,
the final graph replaces those declarations with `rdf:Property`. The source
snapshot remains unchanged for traceability.

The first local constraint marks these classes as pairwise disjoint:

```text
Food ingredient
Beverage
Raw food
Manufactured food
Food with complement
```

## Project Structure

```text
download/
  main.py                  # Entry point - calls src.utils.run_server()
  retrieve.py              # Graph export service used by the API
  pyproject.toml           # Project metadata and dependencies
  uv.lock                  # Deterministic dependency lock file
  openapi.json             # Generated OpenAPI specification
  data/                    # Generated graph files
  src/
    app.py                 # FastAPI application factory
    core/
      config.py            # Settings dataclass and environment loading
    helper/
      client.py            # HTTP SPARQL client
    routers/
      graph.py             # Download API route
    utils/
      runtime.py           # Server bootstrap helper
```

## Architecture

The codebase follows a layered architecture:

```text
routers (FastAPI interface) -> download service (SPARQL export logic) -> helper/client (HTTP SPARQL) -> core/config (settings)
```

- `src/core/config.py` defines API and SPARQL settings loaded from environment variables.
- `src/helper/client.py` sends SPARQL queries to the configured ORKG triplestore.
- `retrieve.py` builds the focused Food KG export queries, merges RDF fragments, and writes graph files.
- `src/routers/graph.py` exposes the download route and maps the selected format to the export service.
- `src/utils/runtime.py` loads `.env`, creates the FastAPI app, and starts Uvicorn.

## Development

Compile the API files:

```bash
uv run python -m py_compile main.py retrieve.py src/app.py src/routers/graph.py
```

Regenerate the OpenAPI specification:

```bash
uv run python -c "from src.app import get_application; from src.core import Settings; get_application(Settings.from_env())"
```

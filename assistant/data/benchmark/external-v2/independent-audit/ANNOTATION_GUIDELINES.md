# Independent External-QA Answerability Audit

Judge each question only against the frozen TSOTSAGraph v2.1.0 release. Do not
inspect model predictions or the existing gold annotation.

Use the archived v2.1.0 graph from <[persistent record withheld during review]>. Load
the Turtle file into an RDF store such as Apache Jena Fuseki, search the food
labels appearing in each question, and inspect only explicit graph assertions.

Use exactly one status:

- `answerable`: the graph explicitly contains every fact needed for a complete answer;
- `partially_answerable`: the graph contains a useful but incomplete answer;
- `unsupported`: the required entity or fact is absent, or the requested relation is outside the graph;
- `ambiguous`: multiple graph interpretations remain plausible and the question cannot be resolved uniquely.

Enter the status in `annotator_status`. Add a short factual note only when the
decision may be unclear. Do not infer ingredients, geography, health effects, or
nutrient values from world knowledge. A food label alone does not establish the
requested fact. Leave no row blank.

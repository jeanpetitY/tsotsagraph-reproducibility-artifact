# Second-annotator pre-freeze revision

This directory records a correction made by the second annotator before the
independent annotation set was frozen. The annotator confirmed the correction
without consulting the first annotator's decisions. The corrected file was
therefore promoted as the final pre-adjudication annotation and is an input to
the reported agreement metrics.

## FoodKG ingredient clarification

The second annotator confirmed a systematic URI-role correction for FoodKG
ingredients. When both targets are available, the curated
`http://purl.org/heals/ingredient/` individual is selected instead of the
generated `http://idea.rpi.edu/heals/kb/ingredientname/` node. When only a
generated ingredient-name node is available, an accepted correspondence is
represented as `skos:closeMatch` rather than `skos:exactMatch`.

The replaced draft is preserved under
`data/agreement/superseded/pre-freeze-foodkg-ingredient-draft/`. The final
annotation is stored at
`data/splits/annotated/annotated_blind_reviewed_annotation/foodkg_ingredient.csv`.
The machine-readable audit record is `revision-manifest.json`.

# Superseded agreement run

This directory preserves the first independent-annotation agreement run for
auditability. It must not be used for reported agreement metrics or gold-standard
adjudication.

The run exposed a source-label parsing defect: every underscore in an ORKG food
component label was treated as a generated prefix separator. Semantic labels such
as `Vitamin_A`, `Vitamin_E`, `Vitamin_B12`, `Phytic_Acid`, and `Animal_Protein`
were therefore truncated before candidate generation. The defect affected the
FDC, ChEBI, and NCIT candidate pools and 11 source entities in the blinded
agreement package.

The archived inputs, second-annotator responses, raw evaluation outputs, and
draft adjudication are retained unchanged except for their relocation into this
directory. A corrected agreement run must be generated from component candidates
and reviews produced after the parser fix.

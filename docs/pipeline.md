# Pipeline and evaluation

## Data and graph

The input stages normalize recipe identifiers and ingredient quantities,
USDA nutrient values per 100 g, profile preferences, and RNI rules.
The graph contains five entity types and seven relations defined in
[schema.json](../config/schema.json). The default recipe nutrient edges
sum ingredient density multiplied by grams divided by 100, then divide by
the serving count. The graph verifier checks relation types, edge values,
node endpoints, and serving-basis consistency.

Ingredient co-occurrence uses positive pointwise mutual information.
Nutrient labels use density thresholds, and the complementarity rules
link ingredients rich in nutrients implicated in absorption.

## Tasks

**Task A** queries recipe candidates in SPARQL, applies ingredient
preferences and exclusions, and ranks candidates with weights of 0.7 for
nutrition fit and 0.3 for preference fit. The answer retains the top three.

**Task B** expands up to two hops from a preferred ingredient. It starts
with 50 g per ingredient, projects the amounts to the energy target, and
adjusts a tagged ingredient for the largest relative nutrient deviation.
Output masses are rounded to whole grams. Nutrition and verification are
then computed from the saved amounts.

## Metrics

Task A ranking uses NDCG@3 and Recall@3. Task B point targets use Nutrition
Pass Rate and Mean Absolute Relative Error. The evaluator checks Task B
nutrition using ingredient masses, USDA densities, and serving counts.
Interval and one-sided targets have a separate bound pass metric.

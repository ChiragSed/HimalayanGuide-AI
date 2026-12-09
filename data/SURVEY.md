# Phase 2: surveys and interaction features

The implementation lives in `src/preprocessing/`. It reads a raw survey CSV, normalizes and validates responses, computes the seven matching features, and writes the cleaned survey, interaction dataset, and quality report.

**The included dataset is synthetic.** No collected responses were available. Its users, preferences, and ratings were generated for demonstration with seed 42. Every interaction has `data_source=synthetic`; synthetic user IDs start with `SYN-`. These labels cannot establish recommendation quality for real travelers.

## Included artifacts

| File | Content |
| --- | --- |
| `user_preferences.csv` | 1,440 normalized responses using the original 11-column contract. |
| `user_destination_interactions.csv` | 7,200 candidate pairs: 120 users multiplied by 60 destinations. |
| `preprocessing_report.json` | Provenance, input/output hashes, cleaning counts, label coverage, feature version, generation settings, and warnings. |
| `../notebooks/preprocessing.ipynb` | Read-only inspection of the generated outputs, labels, and feature ranges. |

The example contains 599 positive labels and 841 negative labels. The remaining 5,760 candidates have blank `rating` and `relevance` values. Rerunning with the same inputs and seed produces the same CSVs in the tested environment. Generated raw examples are omitted from the cleaned project; `--demo` regenerates them when requested. The survey header below replaces the separate header-only template.

## Run

Phase 2 requires Pandas and NumPy, which are already listed in `requirements.txt`.

```powershell
python -m pip install pandas numpy

# Reproduce the included synthetic example.
python -m src.preprocessing.preprocess --demo --users 120 --ratings-per-user 12 --seed 42

# Process collected survey responses; keep the raw CSV separately.
python -m src.preprocessing.preprocess --input data/raw/survey_responses.csv

# Reprocess an existing synthetic CSV with explicit provenance.
python -m src.preprocessing.preprocess --input data/raw/synthetic_survey.csv --source-type synthetic

# Inspect a different dataset without replacing the default derived outputs.
python -m src.preprocessing.preprocess --input data/raw/survey_responses.csv --output-dir data/processed

# Run Phase 1 and Phase 2 tests.
python -m unittest discover -s tests -v
```

On the development machine, the tested executable with Pandas/NumPy is:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m src.preprocessing.preprocess --demo
```

To start without example data, create a CSV at your raw survey path using the header below and run with `--input`. A header-only input produces header-only output CSVs and an explicit no-labels warning. The generator runs only with `--demo`.

The CLI preserves `--input` files and rejects input/output path collisions. Invalid data fails before derived outputs are replaced. Complete output files are staged and replaced individually, with the JSON report published last. This is not a multi-file filesystem transaction: after an interruption, compare output SHA-256 values against the report before consuming the files. Demo generation refuses to replace a cleaned dataset containing non-`SYN-` users; use a different output directory in that case.

## Survey contract

Use precisely these headers, in any order:

```text
user_id,age,budget,trip_duration,travel_style,interests,fitness_level,travel_companion,preferred_season,preferred_destination,rating
```

| Field | Rules |
| --- | --- |
| `user_id` | Required anonymous identifier, up to 128 characters. Read as text to preserve leading zeros. Case-sensitive. `SYN-` is reserved for synthetic users. |
| `age` | Optional integer from 1 to 120. Missing values stay missing and are excluded from the seven model features. |
| `budget` | Required total per-person budget in NPR, from 0 to 1,000,000,000. Numeric strings, `NPR 30,000`, `Rs. 30,000`, and valid South Asian thousands grouping are accepted. Labels such as `medium` and ranges are rejected. |
| `trip_duration` | Required integer from 1 to 90. `5`, `5.0`, and `5 days` are accepted. |
| `travel_style` | Trip pace: `relaxed`, `balanced`, `active`. `relaxing` maps to `relaxed`. Comfort tiers such as `luxury` are not pace values. |
| `interests` | One or more of the eight catalog categories. Use `;`, `,`, or `\|` between selections; comma-containing cells must be CSV-quoted. Categories are deduplicated and sorted. |
| `fitness_level` | `low`, `moderate`, `high`. Aliases: `beginner` → `low`, `medium` → `moderate`, `fit` → `high`. |
| `travel_companion` | `solo`, `couple`, `friends`, `family`. Aliases: `alone` → `solo`, `partner` → `couple`. |
| `preferred_season` | One of `spring`, `summer`, `autumn`, `winter`. `monsoon` maps to `summer`; `fall` maps to `autumn`. |
| `preferred_destination` | Optional existing destination ID or exact catalog name, ignoring case/extra spaces. Cleaned output stores the stable integer ID. No fuzzy name matching. |
| `rating` | Optional integer from 1 to 5 for the specified destination. Requires a destination if supplied. The survey should ask about destination relevance to the stated trip preferences. |

Text undergoes Unicode NFKC normalization, trimming, and whitespace normalization. Categorical matching ignores case. Additional interest aliases are `cultural` → `Culture`, and `religion`/`religious sites` → `Religious`. Blank optional values stay blank; strings such as `unknown` and `N/A` are not imputed as data.

Each user has one trip profile in a dataset. The same user may appear in multiple rows to rate several destinations. Their profile fields must agree across those rows. Exact normalized duplicates are removed and counted. Contradictory profiles or different ratings for the same user–destination pair are rejected, rather than silently averaged or overwritten. Multiple trip snapshots per user require a future schema extension with a separate trip ID.

No survey values are inferred from the rated destination. No scaling, imputation, encoding, or other parameters are fitted on the complete dataset.

## Interaction contract and labels

Each row contains:

- `user_id`, `destination_id` as the unique pair.
- Normalized user context: age, budget, duration, travel style, interests, fitness, companion, and season.
- Destination context: name, region, category, activities, difficulty, cost tier, seasons, and recommended days.
- The seven features below, all finite numbers between 0 and 1.
- `rating`, `relevance`, `data_source`, and `label_source`.

Label rules:

| Input evidence | `rating` | `relevance` | `label_source` |
| --- | --- | --- | --- |
| Supplied survey rating ≥ 4 | Original rating | 1 | `survey_rating` |
| Supplied survey rating < 4 | Original rating | 0 | `survey_rating` |
| Simulated rating | Generated rating | Same threshold | `synthetic_rating` |
| No rating for this pair | Blank | Blank | `unrated` |

A destination choice without a rating remains unlabeled. Unselected destinations are not assumed to be disliked. Raw destination choices and ratings are excluded from the model input features; they are used only to attach labels to the correct pair.

## Feature definitions, version 1.0

These deterministic rules are implemented once in `src/preprocessing/features.py` and should also be used during later prediction.

| Feature | Formula / definition |
| --- | --- |
| `budget_match` | `min(1, total_budget / cost_proxy)`. Provisional whole-experience NPR proxies: low = 5,000; medium = 20,000; high = 60,000. |
| `duration_match` | `min(1, trip_duration / recommended_days)`. Uses Phase 1's destination-duration convention. |
| `interest_similarity` | Cosine similarity of user multi-hot categories against the destination's primary-category vector: `1 / sqrt(number_of_interests)` if it matches, otherwise 0. |
| `fitness_match` | `min(1, fitness_capacity / difficulty_requirement)`, with low/easy = 1, moderate = 2, high/challenging = 3. |
| `season_match` | 1 if the chosen season appears in the destination's best-season list, otherwise 0. |
| `activity_match` | Fraction of destination activity tags covered by the union of activities associated with the user's interests. The explicit taxonomy is in `INTEREST_ACTIVITIES`. |
| `difficulty_match` | Pace preference lookup below; separate from self-reported physical fitness. |

| Travel style | Easy destination | Moderate destination | Challenging destination |
| --- | ---: | ---: | ---: |
| relaxed | 1.0 | 0.5 | 0.0 |
| balanced | 1.0 | 1.0 | 0.5 |
| active | 0.5 | 1.0 | 1.0 |

The cost proxies and compatibility tables are project assumptions, not market prices, empirical coefficients, or activity eligibility rules. Validate/calibrate them with collected data before interpreting recommendation scores. Fitness and difficulty scores are matching inputs, not safety assessments.

## Python API and Phase 3 handoff

```python
import pandas as pd
from src.preprocessing.preprocess import run_pipeline, training_data

result = run_pipeline(
    "data/raw/survey_responses.csv",
    output_dir="data/processed",
    data_source="survey",
)

# X contains exactly the seven features. Unknown ratings are excluded.
X, y, user_groups = training_data(result.interactions)

# When reading generated CSVs, preserve IDs as text.
interactions = pd.read_csv(
    "data/user_destination_interactions.csv",
    dtype={"user_id": str},
)

# Explicit opt-in for the included synthetic demonstration only.
demo_X, demo_y, demo_groups = training_data(interactions, allow_synthetic=True)
```

`preprocess_surveys()` accepts a DataFrame and a validated destination catalog; it returns the cleaned DataFrame and cleaning counts. `build_interactions()` creates the candidate rows. `training_data()` validates label consistency and provenance, selects only rated pairs, and returns features, labels, and user groups. It rejects synthetic data by default.

The implemented Phase 3 loader extends the seven numeric features with eight categorical context fields and uses training-only imputation and encoding. It splits by `user_id`, so the same traveler's ratings do not appear in both training and evaluation. Phase 2's `training_data()` helper remains available for inspecting the seven matching features. See the project root README for the ML workflow, scikit-learn's [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html), and [data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

The synthetic generator combines the seven features with fixed weights, simulated user/destination effects, and random noise to produce integer ratings. Any model performance measured on those ratings describes the simulator, not observed tourist preferences. Collect real ratings, check class coverage, and report data provenance alongside evaluation results.

Phase 2 does not modify SQLite tables, fit a model, or write `encoder.pkl`. The database remains the Phase 1 catalog, while the CSVs form the later training input. Model training and saved artifacts belong to Phase 3.

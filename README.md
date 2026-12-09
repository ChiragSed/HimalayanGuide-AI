# HimalayanGuide AI

**Context-Aware Personalized Travel Recommendation and Intelligent Itinerary Planning for Nepal**

A Nepal travel application built around destination discovery, personalized recommendations,
itineraries, indicative NPR budgets, a Gemini travel assistant, current weather, and maps.

## Run

Use Python 3.11 or newer. The pinned dependencies match the bundled model artifacts.
The repaired workspace reuses its healthy existing Anaconda Python 3.13.9 interpreter.
VS Code's workspace configuration uses that interpreter as its default and places
it first on the PATH in new terminals. Reload the VS Code window after the repair
and open a new terminal before running these commands:

```powershell
python -m pip install -r requirements.txt
python -m ipykernel install --user --name himalayanguide-ai --display-name "HimalayanGuide AI"
python -m database.database
python -m streamlit run app/app.py
```

The database command migrates the schema and updates the catalog without deleting user
records. The application also synchronizes the catalog before map and save operations.
Only create a project-local environment if no compatible healthy environment exists:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name himalayanguide-ai --display-name "HimalayanGuide AI"
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

For this fresh setup, select `.venv\Scripts\python.exe` in VS Code. After moving a
project that uses `.venv`, recreate that environment and register its kernel again;
virtual environments contain interpreter paths.

## Configuration

Keep credentials in `.env`, which is ignored by Git. `.env.example` is the blank setup
template. Existing `.env` values are preserved. Environment variables override the file.

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=
HEIGIT_API_KEY=
ROUTING_PROFILE=driving-car
```

`GEMINI_MODEL` selects the assistant model; its default is `gemini-3.5-flash-lite`.
Optional settings include `GEMINI_TIMEOUT_SECONDS` (default 30) and
`WEATHER_TIMEOUT_SECONDS`; see `.env.example`. Gemini powers the assistant. Weather data
is provided by [Open-Meteo](https://open-meteo.com/) and needs no API key. A missing Gemini
key leaves discovery, planning, itineraries, budgets, saved journeys, weather, and maps
usable. Keys never enter browser state or photo metadata.

The `google-genai` Python SDK sends Gemini requests directly using `GEMINI_API_KEY`.
If Gemini cannot respond, the assistant shows a clean unavailable message while
safe diagnostic details are written to the server log.

`HEIGIT_API_KEY` enables road routing through HeiGIT / openrouteservice at
`https://api.heigit.org/openrouteservice/v2/directions/`. `ROUTING_PROFILE` defaults
to `driving-car`; `foot-walking` is also supported. Optional `ROUTING_TIMEOUT_SECONDS`
defaults to 12. Credentials stay on the server. Without a routing key, maps and ordered
stops remain usable.

## The travel experience

- **Home:** a real Nepal photograph, destination previews, and travel themes.
- **Discover:** browse all destinations by category, region, budget level, difficulty,
  season, duration, and search. Browsing does not invent personal match scores.
- **Plan My Journey:** seven progressive steps collect style, time, budget, companions,
  interests, activity level, and season or month. The existing engine returns up to five
  eligible recommendations. Constraints are not relaxed to fill five slots.
- **Destination details:** preference explanations, current weather, a day-by-day
  itinerary, itemized cost estimates, local photography, photo attribution, and a map.
- **HimalayanGuide Assistant:** Gemini extracts intent, the existing model ranks places,
  and Gemini explains those results. Recommended destinations link to their details,
  itinerary, and route. Opening a destination context does not make a paid API call.
- **Weather:** choose a destination, check conditions, and explicitly refresh. Expired
  readings are not presented as current. Future seasonal preferences are kept separate
  from today's conditions. Current temperature, conditions, humidity, wind, and today's
  rain probability feed the weather suitability guidance. If the provider cannot be
  reached, the page shows "Weather data is temporarily unavailable."
- **My Journey:** save plans to SQLite, choose a current trip, reopen or remove saved
  destinations, and preserve edited route choices.
- **Route Planner:** Folium/OpenStreetMap destination markers, coordinates, nearby
  attractions, ordered stops, and an optional hotel starting point. Successful HeiGIT
  responses draw the returned route geometry and show route distance and estimated travel
  time. Routes keep the selected stop order. Successful results are cached for ten minutes
  by coordinates and routing profile; failures are not cached. A missing key, provider
  failure, or disconnected route keeps the outline with the label
  "Road routing unavailable — showing destination order only."

### Saved journeys without accounts

Each collection has a random private capability in the `journeys` URL parameter. Bookmark
My Journey to reopen that collection after a reload or server restart. Anyone with the
link can access it: keep it private. A new visitor without that link receives a separate
collection. Reads and updates always require the collection ID; there is no shared default
user. SQLite stores the itinerary, recommendation, preferences, budget, and saved route
choices. Weather is refreshed separately rather than treating old saved conditions as live.

### What the scores and estimates mean

The included survey responses and model evaluation are **synthetic demonstrations**.
Preference Match is a recommendation score, not a calibrated chance of enjoyment. The
Random Forest, encoder, model features, ranking formula, itinerary generator, and budget
calculator remain in use. The LLM does not rank destinations or assign scores.

Costs are indicative Nepali adult estimates with the stated room and transportation
assumptions. Confirm actual prices and access before booking. Road distance and estimated
travel time come from successful routing responses; dashed fallback lines show visiting
order and do not supply driving distance or duration. Trekking destinations and stops
are identified from catalog activities/type and do not imply road access to the trail or
summit. Multi-day trekking plans remain outlines where the catalog lacks confirmed trail
stages and acclimatization details.

## Automatic destination photography

After adding a destination to `data/destinations.csv`, run:

```powershell
python scripts/fetch_destination_images.py
```

No paid image API or extra key is needed. The script:

1. Reuses valid local images with recorded licensing and attribution.
2. Searches Wikimedia Commons with the destination name and Nepal, then alternative terms.
3. Ranks relevant photographic candidates and checks their metadata and reusable license.
4. Rejects unsupported formats, unsafe URLs, oversized responses, duplicate photographs,
   malformed images, and unsuitable subject descriptions.
5. Downloads and validates with Pillow, normalizes orientation, and saves optimized JPEGs
   at no more than 1800 × 1400 pixels.
6. Atomically adds `image_path`, `image_source`, `image_source_url`, `image_attribution`,
   `image_license`, and `image_license_url` to the original CSV. Other fields are preserved.
7. Records source metadata, transformation notes, hashes, and retrieval dates in
   `assets/images/credits.json`, then reports successes and failures.

The primary source is the official
[Wikimedia imageinfo API](https://www.mediawiki.org/wiki/API:Imageinfo).
Only metadata-supported CC BY, CC BY-SA, CC0, or public-domain terms are accepted.
Artist, source, license, and original file links are retained. Destination details show
unobtrusive credits; the footer credits the shared hero/fallback. Metadata-based selection
cannot guarantee photographic quality: the credits registry can mark reviewed sources as
`review_status: "rejected"`, with a reason, so later runs replace them and avoid reuse.

Requests are sequential and paced, with bounded retries and `Retry-After` handling.
Repeated provider failures stop further network attempts for that run. A failed destination
is preserved and shows a labeled shared Nepal landscape. Run the same command later to
retry missing images. Streamlit never searches or downloads images during navigation.

```powershell
# Process one destination, or repeat --destination for several.
python scripts/fetch_destination_images.py --destination "Pokhara Lakeside"
# Limit the number of destinations needing photos.
python scripts/fetch_destination_images.py --limit 5
# Reuse bundled, attributed assets without internet access.
python scripts/fetch_destination_images.py --offline
```

## Architecture and source of truth

`data/destinations.csv` is the master destination catalog. Validated imports update SQLite
in place, preserving IDs and references. Models use the existing preference features;
image metadata is presentation data and does not change those features. The application
caches model loading and catalog reads by their file versions. User plans and conversations
are scoped to individual sessions, not globally cached.

```text
HimalayanGuide-AI/
├── app/
│   ├── app.py
│   ├── services.py
│   ├── planning.py
│   ├── journey_state.py
│   ├── page_bootstrap.py
│   ├── pages/
│   │   ├── discover.py
│   │   ├── plan.py
│   │   ├── assistant.py
│   │   ├── destination.py
│   │   ├── weather.py
│   │   ├── maps.py
│   │   └── journey.py
│   └── components/
│       ├── cards.py
│       ├── destination.py
│       ├── images.py
│       ├── itinerary.py
│       ├── navbar.py
│       ├── styles.py
│       └── weather.py
├── assets/
│   ├── css/app.css
│   └── images/                 # Real photographs and credits.json
├── config/settings.py
├── data/                       # Catalog, survey data, interactions, provenance
├── database/
│   ├── database.py
│   ├── journeys.py
│   ├── schema.sql
│   └── himalayanguide.db
├── models/                     # Random Forest, encoder, integrity manifest
├── notebooks/                  # Catalog, preprocessing, model review
├── results/                    # Recorded evaluation and feature importance
├── scripts/fetch_destination_images.py
├── src/
│   ├── images/
│   │   ├── image_fetcher.py
│   │   └── image_manager.py
│   ├── preprocessing/
│   ├── machine_learning/
│   ├── recommendation/
│   ├── itinerary/
│   ├── budget/
│   ├── chatbot/
│   ├── weather/
│   ├── maps/
│   └── travel_planning.py
├── tests/
├── .streamlit/config.toml
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Schema version 2 adds image metadata and `Saved_journeys` to the existing Users,
Destinations, Preferences, Recommendations, Weather, Routes, and Chat_history tables.
Migration is transactional and keeps existing records. Normal conversations and weather
caches still use their existing session/memory behavior.

The training pipeline still produces a Logistic Regression baseline for evaluation. Its
pickle is not required for deployment and is not recreated merely to match a folder diagram.
The Random Forest, encoder, and integrity manifest are required for recommendations.

## Data and evaluation workflows

```powershell
python -m src.preprocessing.preprocess --demo --users 120 --ratings-per-user 12 --seed 42
python -m src.preprocessing.preprocess --input C:/surveys/responses.csv
python -m src.machine_learning.train_model --allow-synthetic
```

Use separate commands as appropriate; the demo option regenerates synthetic raw responses.
Do not replace collected survey data with demo data. See [data/SURVEY.md](data/SURVEY.md).
Model metrics, confusion matrices, and feature importance remain in `results/` and the
model review notebook, outside the traveler interface. Photo enrichment does not retrain
the model or rewrite historical training provenance.

Notebook kernel and execution tooling are included in `requirements.txt`. Open the
project folder in VS Code and select **HimalayanGuide AI** as the notebook kernel.
The registered kernel uses the tested Anaconda interpreter. Use **Run All** so the
setup cell runs before the cells that use its variables. The notebooks find the
project root from their current directory and read the existing data and models.
They do not retrain or replace the bundled artifacts.

Verify the selected kernel in a notebook cell:

```python
import sys
print(sys.executable)
import pandas, numpy, sklearn
```

## Dependencies and tests

`requirements.txt` pins 15 direct dependencies: Streamlit, Folium, streamlit-folium,
Pillow, Pandas, NumPy, scikit-learn, joblib, Matplotlib, `google-genai`, httpx, python-dotenv,
Pydantic, ipykernel, and nbclient. SQLite, weather, and routing HTTP access use the Python
standard library; routing needs no additional SDK.
The assistant uses Google's official Gemini Python client.
Pillow validates and resizes real photographs; it does not generate imagery.

```powershell
python -B -W error::FutureWarning -m unittest discover -s tests -v
python -B -m pip check
```

Tests cover the original backend, UI navigation, progressive preferences, five real model
recommendations, itemized budgets, saved-journey isolation/reopening, schema migration,
Gemini/weather failures, route handoffs, missing images, licensing, repeat photo acquisition,
new destinations, and invalid inputs. API-boundary fixtures avoid paid calls in tests.

## Product update file summary

New files include `app/planning.py`, `app/journey_state.py`, `app/pages/plan.py`,
`destination.py`, `journey.py`, shared destination/itinerary components, `database/journeys.py`,
`src/images/`, the image-fetch script, and image/persistence tests. The existing assistant
page moved from `chatbot.py` to `assistant.py`. Gemini supplies conversation and intent
parsing while the existing Random Forest continues to rank destinations.

Modified files include the entry point, shared services/components/CSS, discovery/weather/maps
pages, database schema and loader, destination image columns, photo credits/assets,
requirements, documentation, and UI tests. No trained model, survey response, or interaction
dataset was deleted. The only page removed at its old path is the renamed assistant page.

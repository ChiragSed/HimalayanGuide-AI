-- Schema version 2. Applied and migrated transactionally by database.py.
-- Enable foreign_keys on EVERY connection before using these tables.
-- All money amounts use NPR; match_score is a fraction in [0, 1].

CREATE TABLE IF NOT EXISTS Users (
    user_id TEXT PRIMARY KEY NOT NULL CHECK (length(trim(user_id)) > 0),
    display_name TEXT NOT NULL DEFAULT 'Traveler' CHECK (length(trim(display_name)) > 0),
    age INTEGER CHECK (age BETWEEN 1 AND 120),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

CREATE TABLE IF NOT EXISTS Destinations (
    destination_id INTEGER PRIMARY KEY CHECK (destination_id > 0),
    name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    region TEXT NOT NULL CHECK (region IN ('Koshi', 'Madhesh', 'Bagmati', 'Gandaki', 'Lumbini', 'Karnali', 'Sudurpaschim')),
    category TEXT NOT NULL CHECK (category IN ('Trekking', 'Adventure', 'Wildlife', 'Culture', 'Religious', 'Nature', 'Family', 'Luxury')),
    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
    activities TEXT NOT NULL CHECK (length(trim(activities)) > 0),
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'moderate', 'challenging')),
    cost_level TEXT NOT NULL CHECK (cost_level IN ('low', 'medium', 'high')),
    best_season TEXT NOT NULL CHECK (best_season IN (
        'spring', 'summer', 'autumn', 'winter',
        'spring;summer', 'spring;autumn', 'spring;winter',
        'summer;autumn', 'summer;winter', 'autumn;winter',
        'spring;summer;autumn', 'spring;summer;winter',
        'spring;autumn;winter', 'summer;autumn;winter',
        'spring;summer;autumn;winter'
    )),
    recommended_days INTEGER NOT NULL CHECK (recommended_days BETWEEN 1 AND 90),
    latitude REAL NOT NULL CHECK (latitude BETWEEN 26.0 AND 31.0),
    longitude REAL NOT NULL CHECK (longitude BETWEEN 80.0 AND 89.0),
    image_url TEXT NOT NULL DEFAULT '' CHECK (image_url = '' OR image_url LIKE 'https://%'),
    image_path TEXT NOT NULL DEFAULT '',
    image_source TEXT NOT NULL DEFAULT '',
    image_source_url TEXT NOT NULL DEFAULT '',
    image_attribution TEXT NOT NULL DEFAULT '',
    image_license TEXT NOT NULL DEFAULT '',
    image_license_url TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

CREATE TABLE IF NOT EXISTS Preferences (
    preference_id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES Users(user_id) ON DELETE CASCADE,
    budget REAL NOT NULL CHECK (budget BETWEEN 0 AND 1000000000),
    trip_duration INTEGER NOT NULL CHECK (trip_duration BETWEEN 1 AND 90),
    travel_style TEXT NOT NULL CHECK (travel_style IN ('relaxed', 'balanced', 'active')),
    interests TEXT NOT NULL CHECK (length(trim(interests)) > 0),
    fitness_level TEXT NOT NULL CHECK (fitness_level IN ('low', 'moderate', 'high')),
    travel_companion TEXT NOT NULL CHECK (travel_companion IN ('solo', 'couple', 'friends', 'family')),
    preferred_season TEXT NOT NULL CHECK (preferred_season IN ('spring', 'summer', 'autumn', 'winter')),
    preferred_destination INTEGER REFERENCES Destinations(destination_id) ON DELETE SET NULL,
    rating INTEGER CHECK (rating BETWEEN 1 AND 5),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (preference_id, user_id)
) STRICT;

CREATE TABLE IF NOT EXISTS Recommendations (
    recommendation_id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES Users(user_id) ON DELETE CASCADE,
    preference_id INTEGER NOT NULL,
    destination_id INTEGER NOT NULL REFERENCES Destinations(destination_id) ON DELETE RESTRICT,
    match_score REAL NOT NULL CHECK (match_score BETWEEN 0 AND 1),
    rank INTEGER NOT NULL CHECK (rank > 0),
    explanation TEXT NOT NULL CHECK (length(trim(explanation)) > 0),
    model_version TEXT NOT NULL CHECK (length(trim(model_version)) > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (preference_id, user_id) REFERENCES Preferences(preference_id, user_id) ON DELETE CASCADE,
    UNIQUE (preference_id, destination_id),
    UNIQUE (preference_id, rank)
) STRICT;

CREATE TABLE IF NOT EXISTS Weather (
    weather_id INTEGER PRIMARY KEY,
    destination_id INTEGER NOT NULL REFERENCES Destinations(destination_id) ON DELETE CASCADE,
    temperature_c REAL NOT NULL CHECK (temperature_c BETWEEN -100 AND 70),
    condition TEXT NOT NULL CHECK (length(trim(condition)) > 0),
    rain_probability REAL CHECK (rain_probability BETWEEN 0 AND 100),
    travel_suitability TEXT NOT NULL CHECK (travel_suitability IN ('good', 'caution', 'poor', 'unknown')),
    source TEXT NOT NULL CHECK (length(trim(source)) > 0),
    observed_at TEXT NOT NULL CHECK (julianday(observed_at) IS NOT NULL),
    fetched_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')) CHECK (julianday(fetched_at) IS NOT NULL),
    expires_at TEXT NOT NULL CHECK (julianday(expires_at) IS NOT NULL AND julianday(expires_at) > julianday(fetched_at)),
    UNIQUE (destination_id, source, observed_at)
) STRICT;

CREATE TABLE IF NOT EXISTS Routes (
    route_id INTEGER PRIMARY KEY,
    origin_destination_id INTEGER NOT NULL REFERENCES Destinations(destination_id) ON DELETE CASCADE,
    destination_id INTEGER NOT NULL REFERENCES Destinations(destination_id) ON DELETE CASCADE,
    transport_mode TEXT NOT NULL CHECK (transport_mode IN ('road', 'walking', 'flight')),
    distance_km REAL NOT NULL CHECK (distance_km > 0 AND distance_km < 10000),
    duration_hours REAL NOT NULL CHECK (duration_hours > 0 AND duration_hours < 3000),
    source TEXT NOT NULL CHECK (length(trim(source)) > 0),
    geometry_json TEXT CHECK (geometry_json IS NULL OR json_valid(geometry_json)),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK (origin_destination_id <> destination_id),
    UNIQUE (origin_destination_id, destination_id, transport_mode, source)
) STRICT;

CREATE TABLE IF NOT EXISTS Chat_history (
    message_id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES Users(user_id) ON DELETE CASCADE,
    session_id TEXT NOT NULL CHECK (length(trim(session_id)) > 0),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

-- A browser's anonymous UUID scopes access; it is not an authenticated account.
-- Save full snapshots so a later edit to a destination does not rewrite a trip.
CREATE TABLE IF NOT EXISTS Saved_journeys (
    journey_id TEXT PRIMARY KEY NOT NULL CHECK (length(journey_id) = 32),
    owner_id TEXT NOT NULL CHECK (length(owner_id) = 32),
    destination_id INTEGER NOT NULL REFERENCES Destinations(destination_id) ON DELETE RESTRICT,
    title TEXT NOT NULL CHECK (length(trim(title)) BETWEEN 1 AND 160),
    preferences_json TEXT NOT NULL CHECK (json_valid(preferences_json) AND json_type(preferences_json) = 'object'),
    journey_json TEXT NOT NULL CHECK (json_valid(journey_json) AND json_type(journey_json) = 'object'),
    is_current INTEGER NOT NULL DEFAULT 0 CHECK (is_current IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_destinations_category_region ON Destinations(category, region);
CREATE INDEX IF NOT EXISTS idx_destinations_region ON Destinations(region);
CREATE INDEX IF NOT EXISTS idx_destinations_cost_difficulty ON Destinations(cost_level, difficulty);
CREATE INDEX IF NOT EXISTS idx_preferences_user ON Preferences(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_preferences_destination ON Preferences(preferred_destination);
CREATE INDEX IF NOT EXISTS idx_recommendations_user ON Recommendations(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_recommendations_destination ON Recommendations(destination_id);
CREATE INDEX IF NOT EXISTS idx_weather_destination_expiry ON Weather(destination_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_routes_destination ON Routes(destination_id);
CREATE INDEX IF NOT EXISTS idx_chat_user_session ON Chat_history(user_id, session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_saved_journeys_owner ON Saved_journeys(owner_id, updated_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_journeys_current ON Saved_journeys(owner_id) WHERE is_current = 1;

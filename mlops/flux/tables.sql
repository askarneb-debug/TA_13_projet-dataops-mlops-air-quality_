-- KAN-29 : mesures OpenAQ rejouees dans Kafka, et previsions de l'API sur ces mesures.
-- Tables separees de air_quality_measurements (KAN-15), qui exige NO2 et O3, absents d'OpenAQ.
CREATE TABLE IF NOT EXISTS public.openaq_measurements (
    location_id BIGINT NOT NULL,
    station TEXT NOT NULL,
    datetime TIMESTAMPTZ NOT NULL,
    pm1 DOUBLE PRECISION,
    pm25 DOUBLE PRECISION,
    relativehumidity DOUBLE PRECISION,
    temperature DOUBLE PRECISION,
    stored_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (location_id, datetime)
);

CREATE TABLE IF NOT EXISTS public.openaq_predictions (
    location_id BIGINT NOT NULL,
    heure_prevue TIMESTAMPTZ NOT NULL,
    pm25_actuel DOUBLE PRECISION NOT NULL,
    pm25_prevu DOUBLE PRECISION NOT NULL,
    model_name TEXT NOT NULL,
    model_version INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (location_id, heure_prevue)
);

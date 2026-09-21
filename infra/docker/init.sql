-- Enable PostGIS and UUID extensions
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Camera registry with PostGIS spatial location
CREATE TABLE IF NOT EXISTS cameras (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    camera_id VARCHAR(50) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    location GEOMETRY(POINT, 4326) NOT NULL,
    latitude FLOAT NOT NULL,
    longitude FLOAT NOT NULL,
    rtsp_url VARCHAR(512) NOT NULL,
    hls_url VARCHAR(512),
    whep_url VARCHAR(512),
    zone_id VARCHAR(100) DEFAULT 'default-zone',
    status VARCHAR(50) DEFAULT 'active',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cameras_camera_id ON cameras(camera_id);
CREATE INDEX IF NOT EXISTS idx_cameras_zone ON cameras(zone_id);
CREATE INDEX IF NOT EXISTS idx_cameras_location ON cameras USING GIST(location);

-- Watchlist for hot lookup & tracking
CREATE TABLE IF NOT EXISTS watchlist (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    plate_number VARCHAR(20) NOT NULL UNIQUE,
    severity VARCHAR(50) DEFAULT 'MEDIUM',
    reason TEXT,
    added_by VARCHAR(255) DEFAULT 'operator',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    expires_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_watchlist_plate ON watchlist(plate_number);
CREATE INDEX IF NOT EXISTS idx_watchlist_severity ON watchlist(severity);

-- ANPR Events (plate sightings)
CREATE TABLE IF NOT EXISTS anpr_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    camera_id VARCHAR(50) NOT NULL,
    plate_number VARCHAR(20) NOT NULL,
    confidence FLOAT DEFAULT 0.0,
    vehicle_type VARCHAR(50) DEFAULT 'car',
    pts_ms BIGINT DEFAULT 0,
    detected_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    bbox JSONB
);

CREATE INDEX IF NOT EXISTS idx_anpr_plate ON anpr_events(plate_number);
CREATE INDEX IF NOT EXISTS idx_anpr_camera ON anpr_events(camera_id);
CREATE INDEX IF NOT EXISTS idx_anpr_detected_at ON anpr_events(detected_at DESC);

-- Alerts table for generated warnings
CREATE TABLE IF NOT EXISTS alerts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_id UUID,
    plate_number VARCHAR(20) NOT NULL,
    camera_id VARCHAR(50) NOT NULL,
    severity VARCHAR(50) DEFAULT 'MEDIUM',
    message TEXT NOT NULL,
    acknowledged BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_alerts_plate ON alerts(plate_number);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at DESC);

-- Vehicle Routes: Traced spatial path across camera sightings
CREATE TABLE IF NOT EXISTS vehicle_routes (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    plate_number VARCHAR(20) NOT NULL UNIQUE,
    path GEOMETRY(LINESTRING, 4326),
    first_sighting TIMESTAMP WITH TIME ZONE,
    last_sighting TIMESTAMP WITH TIME ZONE,
    sighting_count INT DEFAULT 0,
    camera_sequence JSONB DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_routes_plate ON vehicle_routes(plate_number);
CREATE INDEX IF NOT EXISTS idx_routes_path ON vehicle_routes USING GIST(path);

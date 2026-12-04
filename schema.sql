-- SmartBiz PostgreSQL / Supabase Schema (Single-Admin Supplier Directory)
-- Run in Supabase SQL Editor or via Flask-Migrate

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Single Admin Users
CREATE TABLE IF NOT EXISTS admin_users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    username VARCHAR(80) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_admin_users_username ON admin_users (username);

-- 2. Categories
CREATE TABLE IF NOT EXISTS categories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(80) NOT NULL,
    slug VARCHAR(80) NOT NULL UNIQUE,
    is_default BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Materials & Equipment
CREATE TABLE IF NOT EXISTS materials (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(120) NOT NULL,
    slug VARCHAR(120) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_materials_name_trgm ON materials USING GIN (name gin_trgm_ops);

-- 4. Contacts (Suppliers)
CREATE TABLE IF NOT EXISTS contacts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(200),
    primary_contact_person VARCHAR(150),
    designation VARCHAR(120),
    primary_mobile VARCHAR(30),
    primary_mobile_norm VARCHAR(20),
    secondary_contact_person VARCHAR(150),
    secondary_mobile VARCHAR(30),
    secondary_mobile_norm VARCHAR(20),
    landline VARCHAR(30),
    gst_number VARCHAR(20),
    email VARCHAR(255),
    email_lower VARCHAR(255),
    website VARCHAR(255),
    full_address TEXT,
    city VARCHAR(100),
    district VARCHAR(100),
    state VARCHAR(100),
    pin_code VARCHAR(10),
    equipment_supplied TEXT,
    notes TEXT,
    search_vector TSVECTOR,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_contacts_created_desc ON contacts (created_at DESC);
CREATE INDEX IF NOT EXISTS ix_contacts_primary_mobile_norm ON contacts (primary_mobile_norm);
CREATE INDEX IF NOT EXISTS ix_contacts_secondary_mobile_norm ON contacts (secondary_mobile_norm);
CREATE INDEX IF NOT EXISTS ix_contacts_email_lower ON contacts (email_lower);
CREATE INDEX IF NOT EXISTS ix_contacts_gst_number ON contacts (gst_number);
CREATE INDEX IF NOT EXISTS ix_contacts_deleted_at ON contacts (deleted_at);

-- Full-text search & pg_trgm GIN indexes for 10,000+ suppliers
CREATE INDEX IF NOT EXISTS ix_contacts_search_vector_gin ON contacts USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS ix_contacts_company_trgm ON contacts USING GIN (company_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_contacts_person_trgm ON contacts USING GIN (primary_contact_person gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_contacts_city_trgm ON contacts USING GIN (city gin_trgm_ops);

-- 5. Many-to-Many: Contact <-> Categories
CREATE TABLE IF NOT EXISTS contact_categories (
    contact_id UUID NOT NULL REFERENCES contacts(id) ON DELETE CASCADE,
    category_id UUID NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    PRIMARY KEY (contact_id, category_id)
);

-- 6. Many-to-Many: Contact <-> Materials
CREATE TABLE IF NOT EXISTS contact_materials (
    contact_id UUID NOT NULL REFERENCES contacts(id) ON DELETE CASCADE,
    material_id UUID NOT NULL REFERENCES materials(id) ON DELETE CASCADE,
    PRIMARY KEY (contact_id, material_id)
);

CREATE INDEX IF NOT EXISTS ix_contact_materials_mat_contact ON contact_materials (material_id, contact_id);

-- 7. Card Images (Private Supabase Storage references)
CREATE TABLE IF NOT EXISTS card_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    contact_id UUID NOT NULL REFERENCES contacts(id) ON DELETE CASCADE,
    side VARCHAR(10) NOT NULL CHECK (side IN ('front', 'back')),
    storage_path VARCHAR(512) NOT NULL,
    mime_type VARCHAR(50) NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_card_images_contact_side UNIQUE (contact_id, side)
);

CREATE INDEX IF NOT EXISTS ix_card_images_contact_id ON card_images (contact_id);

-- 8. Scan History
CREATE TABLE IF NOT EXISTS scan_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    contact_id UUID NULL REFERENCES contacts(id) ON DELETE SET NULL,
    ocr_engine VARCHAR(50) NOT NULL DEFAULT 'easyocr',
    raw_text_front TEXT,
    raw_text_back TEXT,
    extracted_json JSONB,
    avg_confidence DOUBLE PRECISION,
    duplicate_action VARCHAR(30) NOT NULL DEFAULT 'none',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_scan_history_created_desc ON scan_history (created_at DESC);
CREATE INDEX IF NOT EXISTS ix_scan_history_contact_id ON scan_history (contact_id);

-- Auto-update updated_at & search_vector triggers
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION update_contact_search_vector()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_vector :=
        setweight(to_tsvector('english', coalesce(NEW.company_name, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(NEW.gst_number, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(NEW.primary_contact_person, '') || ' ' || coalesce(NEW.secondary_contact_person, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(NEW.equipment_supplied, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(NEW.full_address, '') || ' ' || coalesce(NEW.city, '') || ' ' || coalesce(NEW.state, '')), 'C') ||
        setweight(to_tsvector('english', coalesce(NEW.email, '') || ' ' || coalesce(NEW.notes, '')), 'D');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_admin_users_updated_at ON admin_users;
CREATE TRIGGER trg_admin_users_updated_at
    BEFORE UPDATE ON admin_users
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS trg_contacts_updated_at ON contacts;
CREATE TRIGGER trg_contacts_updated_at
    BEFORE UPDATE ON contacts
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS trg_contacts_search_vector ON contacts;
CREATE TRIGGER trg_contacts_search_vector
    BEFORE INSERT OR UPDATE ON contacts
    FOR EACH ROW EXECUTE FUNCTION update_contact_search_vector();

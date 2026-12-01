-- The builds of the index specs. Each build keeps its entries in its own schema
-- `index_<id>`, which its builder makes. This table keeps the spec that the build started
-- with and the manifest of its last finished run, so that search finds the current build
-- of a spec in one query.

-- pgvector does not mark itself as trusted, so only a superuser can create it, as the role
-- of `compose.yaml` is. A deployment whose role only owns the database creates it
-- beforehand.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA indexes;

CREATE TABLE indexes.builds (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    spec text NOT NULL,
    -- The builder and its parameters from the spec file, which a later run compares.
    settings jsonb NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    -- Empty until the first run of the build finishes.
    manifest jsonb
);

CREATE INDEX ON indexes.builds (spec, id);

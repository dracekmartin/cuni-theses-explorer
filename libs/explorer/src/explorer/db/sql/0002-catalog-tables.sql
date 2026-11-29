-- The runs of the batch commands, the harvests of OAI, the theses with their versions and
-- the snapshots that synchronization leaves.

CREATE TABLE catalog.runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    command text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    outcome text CHECK (outcome IN ('done', 'stopped', 'failed', 'interrupted')),
    counts jsonb NOT NULL DEFAULT '{}',
    CHECK ((ended_at IS NULL) = (outcome IS NULL))
);

CREATE INDEX runs_open ON catalog.runs (command) WHERE ended_at IS NULL;

-- A harvest of the records changed since a datestamp, or of all records.
CREATE TABLE catalog.harvests (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('changes', 'full')),
    since timestamptz,
    -- The time of DSpace when the harvest started, where the next harvest of changes starts.
    until timestamptz NOT NULL,
    started_run bigint NOT NULL REFERENCES catalog.runs (id),
    finished_run bigint REFERENCES catalog.runs (id),
    abandoned boolean NOT NULL DEFAULT false,
    CHECK (kind = 'changes' OR since IS NULL)
);

-- Where the harvest of each set stands, so that a stopped run continues with the next page.
CREATE TABLE catalog.harvest_sets (
    harvest_id integer NOT NULL REFERENCES catalog.harvests (id),
    set_spec text NOT NULL,
    token text,
    -- The length of the list that DSpace announced, so that a shrinking list shows.
    size integer,
    finished boolean NOT NULL DEFAULT false,
    PRIMARY KEY (harvest_id, set_spec)
);

CREATE TABLE catalog.theses (
    id text PRIMARY KEY,
    current_version integer NOT NULL,
    datestamp timestamptz NOT NULL,
    collection text,
    -- What the fields of access give for the current version. A withdrawal has a column
    -- of its own, because the record keeps its fields of access when DSpace removes it.
    access text NOT NULL CHECK (access IN ('public', 'text locked')),
    access_fields jsonb NOT NULL,
    withdrawn text CHECK (withdrawn IN ('deleted', 'not listed', 'page gone')),
    listed_in integer REFERENCES catalog.harvests (id),
    page_checked_in integer REFERENCES catalog.harvests (id)
);

CREATE TABLE catalog.versions (
    thesis_id text NOT NULL REFERENCES catalog.theses (id),
    version integer NOT NULL CHECK (version >= 1),
    content_hash text NOT NULL,
    datestamp timestamptz NOT NULL,
    run_id bigint NOT NULL REFERENCES catalog.runs (id),
    title text NOT NULL,
    title_language text,
    authors text[] NOT NULL,
    year integer,
    faculty text,
    thesis_type text,
    defence_status text,
    metadata jsonb NOT NULL,
    files jsonb NOT NULL,
    PRIMARY KEY (thesis_id, version)
);

-- Deferred, because synchronization writes a new thesis and its first version together.
ALTER TABLE catalog.theses
    ADD FOREIGN KEY (id, current_version) REFERENCES catalog.versions (thesis_id, version)
    DEFERRABLE INITIALLY DEFERRED;

-- The state of the catalog after a finished harvest, which index builds name.
CREATE TABLE catalog.snapshots (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    harvest_id integer NOT NULL UNIQUE REFERENCES catalog.harvests (id),
    run_id bigint NOT NULL REFERENCES catalog.runs (id),
    taken_at timestamptz NOT NULL DEFAULT now(),
    theses integer NOT NULL,
    public integer NOT NULL,
    text_locked integer NOT NULL,
    withdrawn integer NOT NULL
);

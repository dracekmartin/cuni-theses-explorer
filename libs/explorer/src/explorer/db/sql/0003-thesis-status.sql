-- What DSpace publishes of a thesis now. The queries that read what the catalog publishes
-- (the texts to extract, the counts of a snapshot, the access that the search checks) read
-- this column, so the rule that combines access and withdrawal lives only here.
-- Synchronization still writes and reads `access` and `withdrawn` themselves. A withdrawal
-- outranks the fields of access, because a removed record keeps them.
ALTER TABLE catalog.theses
    ADD COLUMN status text NOT NULL
    GENERATED ALWAYS AS (CASE WHEN withdrawn IS NULL THEN access ELSE 'withdrawn' END) STORED;

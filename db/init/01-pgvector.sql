-- Runs once, when the Postgres data volume is first created.
-- The pgvector image ships the extension files; this turns it on in our database.
CREATE EXTENSION IF NOT EXISTS vector;

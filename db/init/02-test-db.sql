-- Runs once, when the Postgres data volume is first created.
-- A separate database for pytest, so tests can empty tables without touching real data.
CREATE DATABASE policy_rag_test;
\connect policy_rag_test
CREATE EXTENSION IF NOT EXISTS vector;

-- Safe to run again: creates only what is missing.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS contracts (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source     text NOT NULL,          -- where it came from, e.g. 'cuad-development'
    title      text NOT NULL,
    text       text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source, title)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    contract_id bigint NOT NULL REFERENCES contracts ON DELETE CASCADE,
    position    integer NOT NULL,      -- 0 for the first chunk of the contract
    start_char  integer NOT NULL,      -- contracts.text[start_char:end_char], counted from 0
    end_char    integer NOT NULL,
    text        text NOT NULL,
    embedding   vector(384) NOT NULL,  -- size fixed by the embedding model
    UNIQUE (contract_id, position)
);

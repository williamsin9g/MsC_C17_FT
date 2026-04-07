-- schema.sql
-- PostgreSQL database schema for BSI analysis
-- Based on Chapter 4 of the thesis

-- Raw data schema
CREATE SCHEMA IF NOT EXISTS raw;

-- Raw blocks table
CREATE TABLE IF NOT EXISTS raw.blocks (
    block_number BIGINT NOT NULL,
    chain VARCHAR(10) NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    gas_used BIGINT,
    gas_limit BIGINT,
    base_fee NUMERIC,
    tx_count INTEGER,
    validator VARCHAR(42),
    block_size INTEGER,
    collected_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (block_number, chain)
) PARTITION BY LIST (chain);

-- Create partitions for Ethereum (example for Jan 2024)
CREATE TABLE IF NOT EXISTS raw.blocks_eth_2024_01 PARTITION OF raw.blocks
    FOR VALUES IN ('eth') 
    WHERE (timestamp >= '2024-01-01' AND timestamp < '2024-02-01');

-- Raw transactions table
CREATE TABLE IF NOT EXISTS raw.transactions (
    tx_hash VARCHAR(66) NOT NULL PRIMARY KEY,
    block_number BIGINT NOT NULL,
    chain VARCHAR(10) NOT NULL,
    gas_price NUMERIC,
    priority_fee NUMERIC,
    tx_status SMALLINT,
    collected_at TIMESTAMP DEFAULT NOW()
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_blocks_timestamp ON raw.blocks (timestamp);
CREATE INDEX IF NOT EXISTS idx_blocks_chain ON raw.blocks (chain);
CREATE INDEX IF NOT EXISTS idx_blocks_validator ON raw.blocks (validator);
CREATE INDEX IF NOT EXISTS idx_transactions_block ON raw.transactions (block_number, chain);

-- Processed data schema
CREATE SCHEMA IF NOT EXISTS processed;

-- Daily statistics table
CREATE TABLE IF NOT EXISTS processed.daily_stats (
    date DATE NOT NULL,
    chain VARCHAR(10) NOT NULL,
    block_count INTEGER,
    mean_interval NUMERIC,
    median_interval NUMERIC,
    std_interval NUMERIC,
    cv NUMERIC,
    delayed_count INTEGER,
    delay_freq NUMERIC,
    tx_count INTEGER,
    mean_base_fee NUMERIC,
    mean_gas_util NUMERIC,
    PRIMARY KEY (date, chain)
);

-- BSI scores table
CREATE TABLE IF NOT EXISTS processed.bsi_scores (
    date DATE NOT NULL,
    chain VARCHAR(10) NOT NULL,
    cv_component NUMERIC,
    delay_component NUMERIC,
    elasticity_component NUMERIC,
    bsi_score NUMERIC,
    w1 NUMERIC,
    w2 NUMERIC,
    w3 NUMERIC,
    PRIMARY KEY (date, chain)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_daily_stats_date ON processed.daily_stats (date);
CREATE INDEX IF NOT EXISTS idx_daily_stats_chain ON processed.daily_stats (chain);
CREATE INDEX IF NOT EXISTS idx_bsi_date ON processed.bsi_scores (date);
CREATE INDEX IF NOT EXISTS idx_bsi_chain ON processed.bsi_scores (chain);

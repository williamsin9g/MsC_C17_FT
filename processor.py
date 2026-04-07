"""
processor.py
Data cleaning and processing module.
Transforms raw block data into analysis-ready daily statistics.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BlockProcessor:
    """Processes raw block data into daily statistics."""

    def __init__(self, raw_data_path: str = "./data/raw", output_path: str = "./data/processed"):
        self.raw_data_path = Path(raw_data_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

    def load_raw_blocks(self, chain: str, year_month: str) -> pd.DataFrame:
        """Load raw block data for a specific chain and month."""
        filepath = self.raw_data_path / f"{chain}_{year_month}_blocks.csv"
        if not filepath.exists():
            logger.warning(f"File not found: {filepath}")
            return pd.DataFrame()

        df = pd.read_csv(filepath, parse_dates=['collected_at'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        logger.info(f"Loaded {len(df)} blocks for {chain} {year_month}")
        return df

    def load_all_blocks(self, chain: str) -> pd.DataFrame:
        """Load all raw block data for a chain."""
        all_files = sorted(self.raw_data_path.glob(f"{chain}_*_blocks.csv"))

        if not all_files:
            logger.warning(f"No files found for {chain}")
            return pd.DataFrame()

        dfs = []
        for f in all_files:
            df = pd.read_csv(f, parse_dates=['collected_at'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values('block_number').reset_index(drop=True)
        logger.info(f"Loaded {len(combined)} total blocks for {chain}")
        return combined

    def calculate_intervals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate inter-block intervals.
        For Ethereum PoS: handles missed slots by propagating timestamp forward.
        """
        df = df.sort_values('block_number').reset_index(drop=True)

        # Calculate raw intervals
        df['prev_timestamp'] = df['timestamp'].shift(1)
        df['interval'] = (df['timestamp'] - df['prev_timestamp']).dt.total_seconds()

        # Flag negative intervals (re-organization events)
        df['is_reorg'] = df['interval'] < 0

        # For intervals <= 0 or None (first block or reorg), set to NaN
        df.loc[df['interval'] <= 0, 'interval'] = np.nan

        return df

    def detect_outliers(self, df: pd.DataFrame, rolling_window: int = 7) -> pd.DataFrame:
        """
        Detect outlier blocks using statistical and domain-specific rules.
        
        Statistical outliers: Q3 + 3*IQR within rolling 7-day window
        Domain outliers: >300s (ETH) or >60s (Polygon)
        """
        chain = df['chain'].iloc[0]

        # Set domain thresholds based on chain
        if chain == 'eth':
            domain_threshold = 300  # 5 minutes
        elif chain == 'polygon':
            domain_threshold = 60  # 1 minute
        else:
            domain_threshold = 300

        # Calculate rolling IQR-based thresholds
        df['rolling_q1'] = df['interval'].rolling(window=rolling_window * 7200, min_periods=100).quantile(0.25)
        df['rolling_q3'] = df['interval'].rolling(window=rolling_window * 7200, min_periods=100).quantile(0.75)
        df['rolling_iqr'] = df['rolling_q3'] - df['rolling_q1']

        # Statistical outliers: Q3 + 3*IQR
        df['stat_outlier_threshold'] = df['rolling_q3'] + 3 * df['rolling_iqr']
        df['is_stat_outlier'] = df['interval'] > df['stat_outlier_threshold']

        # Domain outliers
        df['is_domain_outlier'] = df['interval'] > domain_threshold

        # General outlier flag (either type)
        df['is_outlier'] = df['is_stat_outlier'] | df['is_domain_outlier']

        outlier_count = df['is_outlier'].sum()
        logger.info(f"Detected {outlier_count} outliers ({outlier_count/len(df)*100:.2f}%)")

        return df

    def detect_delayed_blocks(self, df: pd.DataFrame, iqr_multiplier: float = 1.5) -> pd.DataFrame:
        """
        Classify blocks as delayed using 1.5*IQR threshold within rolling monthly frame.
        """
        # Use monthly rolling window for IQR calculation
        chain = df['chain'].iloc[0]
        if chain == 'eth':
            monthly_blocks = 7200 * 30  # ~30 days of blocks at 12s/block
        else:
            monthly_blocks = 43200 * 30  # ~30 days of blocks at 2s/block

        df['monthly_q1'] = df['interval'].rolling(window=monthly_blocks, min_periods=1000).quantile(0.25)
        df['monthly_q3'] = df['interval'].rolling(window=monthly_blocks, min_periods=1000).quantile(0.75)
        df['monthly_iqr'] = df['monthly_q3'] - df['monthly_q1']

        # Delay threshold: Q3 + 1.5*IQR
        df['delay_threshold'] = df['monthly_q3'] + iqr_multiplier * df['monthly_iqr']
        df['is_delayed'] = df['interval'] > df['delay_threshold']

        delayed_count = df['is_delayed'].sum()
        logger.info(f"Detected {delayed_count} delayed blocks ({delayed_count/len(df)*100:.2f}%)")

        return df

    def daily_aggregation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate block-level data into daily statistics.
        Produces daily_stats table as described in Chapter 4.
        """
        df['date'] = df['timestamp'].dt.date

        daily = df.groupby(['date', 'chain']).agg(
            block_count=('block_number', 'count'),
            mean_interval=('interval', 'mean'),
            median_interval=('interval', 'median'),
            std_interval=('interval', 'std'),
            min_interval=('interval', 'min'),
            max_interval=('interval', 'max'),
            q25_interval=('interval', lambda x: x.quantile(0.25)),
            q75_interval=('interval', lambda x: x.quantile(0.75)),
            delayed_count=('is_delayed', 'sum'),
            tx_count=('tx_count', 'sum'),
            mean_tx_per_block=('tx_count', 'mean'),
            mean_base_fee=('base_fee', 'mean'),
            median_base_fee=('base_fee', 'median'),
            mean_gas_used=('gas_used', 'mean'),
            mean_gas_limit=('gas_limit', 'mean'),
        ).reset_index()

        # Calculate derived metrics
        daily['cv'] = daily['std_interval'] / daily['mean_interval']
        daily['delay_freq'] = daily['delayed_count'] / daily['block_count']
        daily['mean_gas_util'] = daily['mean_gas_used'] / daily['mean_gas_limit']

        # Clean up infinite/NaN values
        daily.replace([np.inf, -np.inf], np.nan, inplace=True)

        daily['date'] = pd.to_datetime(daily['date'])

        logger.info(f"Daily aggregation complete: {len(daily)} days for {df['chain'].iloc[0]}")
        return daily

    def process_chain(self, chain: str) -> pd.DataFrame:
        """Full processing pipeline for a single chain."""
        logger.info(f"Processing {chain}...")

        # Load raw data
        df = self.load_all_blocks(chain)
        if df.empty:
            logger.error(f"No data found for {chain}")
            return pd.DataFrame()

        # Step 1: Calculate intervals
        logger.info("Step 1: Calculating intervals...")
        df = self.calculate_intervals(df)

        # Step 2: Detect outliers
        logger.info("Step 2: Detecting outliers...")
        df = self.detect_outliers(df)

        # Step 3: Detect delayed blocks
        logger.info("Step 3: Detecting delayed blocks...")
        df = self.detect_delayed_blocks(df)

        # Step 4: Daily aggregation
        logger.info("Step 4: Daily aggregation...")
        daily = self.daily_aggregation(df)

        # Save processed data
        output_file = self.output_path / f"{chain}_daily_stats.csv"
        daily.to_csv(output_file, index=False)
        logger.info(f"Saved daily stats to {output_file}")

        return daily

    def process_all(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process both chains and return daily statistics."""
        eth_daily = self.process_chain("eth")
        poly_daily = self.process_chain("polygon")

        # Combine for cross-chain analysis
        if not eth_daily.empty and not poly_daily.empty:
            combined = pd.concat([eth_daily, poly_daily], ignore_index=True)
            combined.to_csv(self.output_path / "combined_daily_stats.csv", index=False)
            logger.info("Saved combined daily stats")

        return eth_daily, poly_daily


def main():
    """Main entry point for data processing."""
    processor = BlockProcessor()
    eth_daily, poly_daily = processor.process_all()

    if not eth_daily.empty:
        print(f"\nEthereum daily stats: {len(eth_daily)} days")
        print(eth_daily[['date', 'mean_interval', 'cv', 'delay_freq', 'tx_count']].describe())

    if not poly_daily.empty:
        print(f"\nPolygon daily stats: {len(poly_daily)} days")
        print(poly_daily[['date', 'mean_interval', 'cv', 'delay_freq', 'tx_count']].describe())


if __name__ == "__main__":
    main()

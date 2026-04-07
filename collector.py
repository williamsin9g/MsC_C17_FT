"""
collector.py
Data acquisition module for Ethereum and Polygon block data.
Fetches block and transaction data from Etherscan/Polygonscan APIs.
"""

import requests
import time
import json
import os
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Configuration for data collection."""
    eth_api_key: str = ""  # TODO: Add your Etherscan API key
    poly_api_key: str = ""  # TODO: Add your Polygonscan API key
    eth_api_url: str = "https://api.etherscan.io/api"
    poly_api_url: str = "https://api.polygonscan.com/api"
    rate_limit: int = 5  # requests per second
    max_retries: int = 3
    retry_delay: float = 1.0  # seconds
    output_dir: str = "./data/raw"
    checkpoint_file: str = "./data/checkpoints.json"


class RateLimiter:
    """Token bucket rate limiter for API calls."""

    def __init__(self, rate: int = 5, burst: int = 10):
        self.rate = rate
        self.burst = burst
        self.tokens = burst
        self.last_refill = time.time()

    def wait(self):
        """Wait if necessary to respect rate limit."""
        now = time.time()
        elapsed = now - self.last_refill
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        self.last_refill = now

        if self.tokens < 1:
            sleep_time = (1 - self.tokens) / self.rate
            time.sleep(sleep_time)
            self.tokens = 0
        else:
            self.tokens -= 1


class BlockCollector:
    """Collects block data from blockchain explorer APIs."""

    def __init__(self, config: Config):
        self.config = config
        self.rate_limiter = RateLimiter(rate=config.rate_limit, burst=10)
        self.session = requests.Session()
        self._load_checkpoint()

    def _load_checkpoint(self):
        """Load collection checkpoint to resume interrupted runs."""
        if os.path.exists(self.config.checkpoint_file):
            with open(self.config.checkpoint_file, 'r') as f:
                self.checkpoints = json.load(f)
        else:
            self.checkpoints = {}

    def _save_checkpoint(self):
        """Save current collection progress."""
        os.makedirs(os.path.dirname(self.config.checkpoint_file), exist_ok=True)
        with open(self.config.checkpoint_file, 'w') as f:
            json.dump(self.checkpoints, f, indent=2)

    def _api_request(self, url: str, params: dict, retries: int = None) -> Optional[dict]:
        """Make an API request with rate limiting and retry logic."""
        if retries is None:
            retries = self.config.max_retries

        for attempt in range(retries):
            self.rate_limiter.wait()
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()

                if data.get('status') == '1' or data.get('message') == 'OK':
                    return data
                elif 'Max rate limit reached' in str(data.get('result', '')):
                    logger.warning("Rate limit hit, waiting 5 seconds...")
                    time.sleep(5)
                    continue
                else:
                    logger.warning(f"API error: {data.get('message', 'Unknown')} - {data.get('result', '')}")
                    return None

            except requests.exceptions.RequestException as e:
                logger.warning(f"Request failed (attempt {attempt + 1}/{retries}): {e}")
                time.sleep(self.config.retry_delay * (2 ** attempt))

        logger.error(f"All {retries} attempts failed for {url}")
        return None

    def get_block_number_by_timestamp(self, chain: str, timestamp: int, closest: str = "before") -> Optional[int]:
        """Get the block number closest to a given timestamp."""
        if chain == "eth":
            url = self.config.eth_api_url
            api_key = self.config.eth_api_key
        elif chain == "polygon":
            url = self.config.poly_api_url
            api_key = self.config.poly_api_key
        else:
            raise ValueError(f"Unknown chain: {chain}")

        params = {
            "module": "block",
            "action": "getblocknobytime",
            "timestamp": timestamp,
            "closest": closest,
            "apikey": api_key
        }

        data = self._api_request(url, params)
        if data and data.get('result'):
            return int(data['result'])
        return None

    def get_block_by_number(self, chain: str, block_number: int) -> Optional[dict]:
        """Get block data by block number."""
        if chain == "eth":
            url = self.config.eth_api_url
            api_key = self.config.eth_api_key
        elif chain == "polygon":
            url = self.config.poly_api_url
            api_key = self.config.poly_api_key
        else:
            raise ValueError(f"Unknown chain: {chain}")

        params = {
            "module": "proxy",
            "action": "eth_getBlockByNumber",
            "tag": hex(block_number),
            "boolean": "true",
            "apikey": api_key
        }

        data = self._api_request(url, params)
        if data and data.get('result'):
            return data['result']
        return None

    def extract_block_fields(self, raw_block: dict, chain: str) -> dict:
        """Extract relevant fields from raw block data."""
        try:
            block = {
                'block_number': int(raw_block['number'], 16),
                'chain': chain,
                'timestamp': int(raw_block['timestamp'], 16),
                'gas_used': int(raw_block['gasUsed'], 16),
                'gas_limit': int(raw_block['gasLimit'], 16),
                'tx_count': len(raw_block.get('transactions', [])),
                'validator': raw_block.get('miner', raw_block.get('validator', '')),
                'block_size': int(raw_block.get('size', '0x0'), 16),
                'collected_at': datetime.utcnow().isoformat()
            }

            # EIP-1559 base fee (post-London)
            if 'baseFeePerGas' in raw_block:
                block['base_fee'] = int(raw_block['baseFeePerGas'], 16)
            else:
                block['base_fee'] = None

            return block
        except (KeyError, ValueError, TypeError) as e:
            logger.error(f"Error extracting block fields: {e}")
            return None

    def collect_day(self, chain: str, date: datetime) -> List[dict]:
        """Collect all blocks for a single day."""
        date_str = date.strftime('%Y-%m-%d')
        checkpoint_key = f"{chain}_{date_str}"

        if checkpoint_key in self.checkpoints:
            logger.info(f"Skipping {checkpoint_key} (already collected)")
            return []

        start_ts = int(date.replace(hour=0, minute=0, second=0).timestamp())
        end_ts = int(date.replace(hour=23, minute=59, second=59).timestamp())

        start_block = self.get_block_number_by_timestamp(chain, start_ts, "after")
        end_block = self.get_block_number_by_timestamp(chain, end_ts, "before")

        if not start_block or not end_block:
            logger.error(f"Could not determine block range for {chain} on {date_str}")
            return []

        blocks = []
        for block_num in range(start_block, end_block + 1):
            raw_block = self.get_block_by_number(chain, block_num)
            if raw_block:
                block_data = self.extract_block_fields(raw_block, chain)
                if block_data:
                    blocks.append(block_data)

            # Progress logging every 1000 blocks
            if (block_num - start_block) % 1000 == 0 and block_num > start_block:
                logger.info(f"  {chain} {date_str}: block {block_num}/{end_block} ({len(blocks)} collected)")

        # Mark as complete
        self.checkpoints[checkpoint_key] = {
            'date': date_str,
            'chain': chain,
            'start_block': start_block,
            'end_block': end_block,
            'blocks_collected': len(blocks),
            'completed_at': datetime.utcnow().isoformat()
        }
        self._save_checkpoint()

        return blocks

    def collect_range(self, chain: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Collect blocks for a date range and return as DataFrame."""
        logger.info(f"Starting collection: {chain} from {start_date.date()} to {end_date.date()}")

        all_blocks = []
        current_date = start_date

        total_days = (end_date - start_date).days + 1

        with tqdm(total=total_days, desc=f"Collecting {chain}") as pbar:
            while current_date <= end_date:
                blocks = self.collect_day(chain, current_date)
                all_blocks.extend(blocks)
                current_date += timedelta(days=1)
                pbar.update(1)

                # Save intermediate results every 7 days
                if len(all_blocks) > 0 and current_date.day % 7 == 0:
                    self._save_intermediate(chain, all_blocks, current_date)

        df = pd.DataFrame(all_blocks)
        logger.info(f"Collection complete: {chain} - {len(df)} blocks collected")
        return df

    def _save_intermediate(self, chain: str, blocks: list, date: datetime):
        """Save intermediate results to avoid data loss."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        filename = f"{chain}_{date.strftime('%Y%m')}_partial.json"
        filepath = os.path.join(self.config.output_dir, filename)

        with open(filepath, 'w') as f:
            json.dump(blocks[-10000:], f)  # Save last 10k blocks as backup

    def save_to_csv(self, df: pd.DataFrame, chain: str, date: datetime):
        """Save collected data to CSV."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        filename = f"{chain}_{date.strftime('%Y%m')}_blocks.csv"
        filepath = os.path.join(self.config.output_dir, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {len(df)} blocks to {filepath}")


def main():
    """Main entry point for data collection."""
    config = Config()

    if not config.eth_api_key or not config.poly_api_key:
        logger.error("API keys not set. Please add your keys to Config class or .env file.")
        logger.info("Get free API keys from:")
        logger.info("  Etherscan: https://etherscan.io/apis")
        logger.info("  Polygonscan: https://polygonscan.com/apis")
        return

    collector = BlockCollector(config)

    # Define observation period
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2025, 12, 31)

    # Collect Ethereum data
    eth_df = collector.collect_range("eth", start_date, end_date)
    collector.save_to_csv(eth_df, "eth", end_date)

    # Collect Polygon data
    poly_df = collector.collect_range("polygon", start_date, end_date)
    collector.save_to_csv(poly_df, "polygon", end_date)

    logger.info("Data collection complete for both chains.")


if __name__ == "__main__":
    main()

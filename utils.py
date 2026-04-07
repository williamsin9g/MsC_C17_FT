"""
utils.py
Shared utility functions for the thesis analysis pipeline.
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_directories(base_path: str = "."):
    """Create all required directories for the analysis pipeline."""
    dirs = [
        f"{base_path}/data/raw",
        f"{base_path}/data/processed",
        f"{base_path}/data/stats",
        f"{base_path}/data/checkpoints",
        f"{base_path}/outputs/figures",
        f"{base_path}/outputs/tables",
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

    logger.info("Directories created")


def load_env_config() -> dict:
    """Load configuration from .env file."""
    from dotenv import load_dotenv
    load_dotenv()

    return {
        'eth_api_key': os.getenv('ETHERSCAN_API_KEY', ''),
        'poly_api_key': os.getenv('POLYGONSCAN_API_KEY', ''),
    }


def validate_data(df: pd.DataFrame, required_columns: list) -> bool:
    """Validate that a DataFrame has required columns and no all-NaN columns."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return False

    for col in required_columns:
        if df[col].isna().all():
            logger.warning(f"Column '{col}' is all NaN")

    return True


def format_p_value(p: float) -> str:
    """Format p-value for display."""
    if p < 0.0001:
        return "< 0.0001"
    elif p < 0.001:
        return f"{p:.4f}"
    elif p < 0.01:
        return f"{p:.3f}"
    else:
        return f"{p:.2f}"


def format_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return f"{d:.3f} (negligible)"
    elif abs_d < 0.5:
        return f"{d:.3f} (small)"
    elif abs_d < 0.8:
        return f"{d:.3f} (medium)"
    else:
        return f"{d:.3f} (large)"


def create_summary_table(results: dict, output_path: str = None) -> pd.DataFrame:
    """Create a summary table from statistical results."""
    rows = []

    for category, category_results in results.items():
        if isinstance(category_results, dict):
            for metric, metric_results in category_results.items():
                if isinstance(metric_results, dict) and 't_statistic' in metric_results:
                    rows.append({
                        'Category': category,
                        'Metric': metric,
                        'Mean (Group 1)': f"{metric_results.get('mean1', 'N/A'):.4f}",
                        'Mean (Group 2)': f"{metric_results.get('mean2', 'N/A'):.4f}",
                        't-statistic': f"{metric_results['t_statistic']:.3f}",
                        'p-value': format_p_value(metric_results['p_value']),
                        'Cohen\'s d': format_cohens_d(metric_results.get('cohens_d', 0)),
                        'Significant': 'Yes' if metric_results.get('significant_005', False) else 'No'
                    })

    summary = pd.DataFrame(rows)

    if output_path:
        summary.to_csv(output_path, index=False)
        logger.info(f"Summary table saved to {output_path}")

    return summary

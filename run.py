"""
run.py
Main entry point for the thesis analysis pipeline.
Runs all stages: collection -> processing -> metrics -> stats -> validation -> visualization.
"""

import argparse
import logging
import sys
import os
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('analysis.log')
    ]
)
logger = logging.getLogger(__name__)


def run_collection(start_date: str, end_date: str):
    """Stage 1: Data Collection."""
    from collector import Config, BlockCollector

    config = Config()

    if not config.eth_api_key or not config.poly_api_key:
        logger.error("API keys not set! Create a .env file with:")
        logger.error("  ETHERSCAN_API_KEY=your_key_here")
        logger.error("  POLYGONSCAN_API_KEY=your_key_here")
        return False

    collector = BlockCollector(config)

    from datetime import datetime as dt
    start = dt.strptime(start_date, "%Y-%m-%d")
    end = dt.strptime(end_date, "%Y-%m-%d")

    logger.info(f"Collecting data from {start_date} to {end_date}")

    eth_df = collector.collect_range("eth", start, end)
    poly_df = collector.collect_range("polygon", start, end)

    if not eth_df.empty:
        collector.save_to_csv(eth_df, "eth", end)
    if not poly_df.empty:
        collector.save_to_csv(poly_df, "polygon", end)

    return True


def run_processing():
    """Stage 2: Data Processing."""
    from processor import BlockProcessor

    processor = BlockProcessor()
    eth_daily, poly_daily = processor.process_all()

    if eth_daily.empty or poly_daily.empty:
        logger.error("Processing failed: no data produced")
        return False

    logger.info(f"Processing complete: ETH {len(eth_daily)} days, POLY {len(poly_daily)} days")
    return True


def run_metrics():
    """Stage 3: BSI Computation."""
    from metrics import BSIComputer

    computer = BSIComputer()

    try:
        eth_df = computer.load_daily_stats("eth")
        poly_df = computer.load_daily_stats("polygon")
    except FileNotFoundError:
        logger.error("Daily stats not found. Run processing first.")
        return False

    if eth_df.empty or poly_df.empty:
        logger.error("No data loaded")
        return False

    # Prepare components
    eth_comp, poly_comp = computer.prepare_bsi_components(eth_df, poly_df)

    # Fit PCA
    import pandas as pd
    combined = pd.concat([eth_comp, poly_comp], ignore_index=True)
    pca_results = computer.fit_pca(combined)

    # Compute BSI
    eth_bsi = computer.compute_bsi(eth_comp)
    poly_bsi = computer.compute_bsi(poly_comp)

    # Sensitivity
    sensitivity = computer.sensitivity_analysis(combined)

    # Save
    eth_bsi.to_csv("./data/processed/eth_bsi_scores.csv", index=False)
    poly_bsi.to_csv("./data/processed/polygon_bsi_scores.csv", index=False)
    sensitivity.to_csv("./data/processed/sensitivity_analysis.csv", index=False)

    logger.info("BSI computation complete")
    return True


def run_statistics():
    """Stage 4: Statistical Analysis."""
    from stats import StatisticalAnalyzer

    analyzer = StatisticalAnalyzer()
    results = analyzer.full_analysis()

    logger.info("Statistical analysis complete")
    return True


def run_validation():
    """Stage 5: Validation Experiments."""
    from validation import BSIValidator

    validator = BSIValidator()
    results = validator.full_validation()

    logger.info("Validation complete")
    return True


def run_visualization():
    """Stage 6: Generate Visualizations."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
    except ImportError:
        logger.error("matplotlib/seaborn not installed")
        return False

    # Load data
    try:
        eth_bsi = pd.read_csv("./data/processed/eth_bsi_scores.csv", parse_dates=['date'])
        poly_bsi = pd.read_csv("./data/processed/polygon_bsi_scores.csv", parse_dates=['date'])
    except FileNotFoundError:
        logger.error("BSI scores not found. Run metrics first.")
        return False

    os.makedirs("./outputs/figures", exist_ok=True)

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)

    # Figure 1: BSI Time Series
    fig, ax = plt.subplots()
    ax.plot(eth_bsi['date'], eth_bsi['bsi_score'], label='Ethereum', alpha=0.7, linewidth=0.8)
    ax.plot(poly_bsi['date'], poly_bsi['bsi_score'], label='Polygon', alpha=0.7, linewidth=0.8)
    ax.axvline(x=pd.Timestamp('2024-03-13'), color='red', linestyle='--', label='Dencun')
    ax.set_xlabel('Date')
    ax.set_ylabel('BSI Score (lower = better)')
    ax.set_title('Block Stability Index: Ethereum vs Polygon (2024-2025)')
    ax.legend()
    plt.tight_layout()
    plt.savefig('./outputs/figures/bsi_timeseries.png', dpi=300)
    plt.close()

    # Figure 2: Component Distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    dencun = pd.Timestamp('2024-03-13')
    eth_pre = eth_bsi[eth_bsi['date'] < dencun]
    eth_post = eth_bsi[eth_bsi['date'] >= dencun]

    for i, (comp, label) in enumerate([('cv_norm', 'CV'), ('delay_norm', 'DelayFreq'), 
                                        ('elasticity_norm', 'Elasticity')]):
        if comp in eth_bsi.columns:
            axes[i].hist(eth_pre[comp].dropna(), bins=30, alpha=0.5, label='Pre-Dencun', density=True)
            axes[i].hist(eth_post[comp].dropna(), bins=30, alpha=0.5, label='Post-Dencun', density=True)
            axes[i].hist(poly_bsi[comp].dropna(), bins=30, alpha=0.5, label='Polygon', density=True)
            axes[i].set_xlabel(label)
            axes[i].set_ylabel('Density')
            axes[i].set_title(f'{label} Distribution')
            axes[i].legend()

    plt.tight_layout()
    plt.savefig('./outputs/figures/component_distributions.png', dpi=300)
    plt.close()

    # Figure 3: BSI Box Plot by Period
    fig, ax = plt.subplots()
    data_for_box = []
    labels = []

    if 'bsi_score' in eth_pre.columns:
        data_for_box.append(eth_pre['bsi_score'].dropna().values)
        labels.append('ETH\nPre-Dencun')
    if 'bsi_score' in eth_post.columns:
        data_for_box.append(eth_post['bsi_score'].dropna().values)
        labels.append('ETH\nPost-Dencun')
    if 'bsi_score' in poly_bsi.columns:
        data_for_box.append(poly_bsi['bsi_score'].dropna().values)
        labels.append('Polygon')

    ax.boxplot(data_for_box, labels=labels)
    ax.set_ylabel('BSI Score (lower = better)')
    ax.set_title('BSI Distribution Comparison')
    plt.tight_layout()
    plt.savefig('./outputs/figures/bsi_boxplot.png', dpi=300)
    plt.close()

    logger.info("Visualizations saved to ./outputs/figures/")
    return True


def main():
    parser = argparse.ArgumentParser(description='Thesis Analysis Pipeline')
    parser.add_argument('stage', choices=['all', 'collect', 'process', 'metrics', 
                                           'stats', 'validate', 'visualize'],
                        help='Pipeline stage to run')
    parser.add_argument('--start-date', default='2024-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', default='2025-12-31', help='End date (YYYY-MM-DD)')

    args = parser.parse_args()

    stages = {
        'collect': lambda: run_collection(args.start_date, args.end_date),
        'process': run_processing,
        'metrics': run_metrics,
        'stats': run_statistics,
        'validate': run_validation,
        'visualize': run_visualization,
    }

    if args.stage == 'all':
        # Run all stages in order
        for stage_name, stage_func in stages.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Running stage: {stage_name}")
            logger.info(f"{'='*60}")
            success = stage_func()
            if not success:
                logger.error(f"Stage {stage_name} failed. Stopping pipeline.")
                sys.exit(1)
    else:
        # Run single stage
        logger.info(f"Running stage: {args.stage}")
        success = stages[args.stage]()
        if not success:
            logger.error(f"Stage {args.stage} failed.")
            sys.exit(1)

    logger.info("\nPipeline complete!")


if __name__ == "__main__":
    main()

"""
stats.py
Statistical analysis module.
Implements Welch's t-tests, Pearson correlations with Fisher z-transform,
event-study regressions, and K-fold time-series cross-validation.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Optional, List
import logging
from itertools import combinations

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """Performs statistical tests for BSI analysis."""

    def __init__(self, data_path: str = "./data/processed"):
        self.data_path = data_path

    def load_bsi_scores(self, chain: str) -> pd.DataFrame:
        """Load BSI scores for a chain."""
        filepath = f"{self.data_path}/{chain}_bsi_scores.csv"
        df = pd.read_csv(filepath, parse_dates=['date'])
        return df.sort_values('date').reset_index(drop=True)

    def load_daily_stats(self, chain: str) -> pd.DataFrame:
        """Load daily statistics for a chain."""
        filepath = f"{self.data_path}/{chain}_daily_stats.csv"
        df = pd.read_csv(filepath, parse_dates=['date'])
        return df.sort_values('date').reset_index(drop=True)

    def welch_ttest(self, group1: np.ndarray, group2: np.ndarray, 
                    label1: str = "Group 1", label2: str = "Group 2") -> Dict:
        """
        Perform Welch's t-test (does not assume equal variances).
        Returns t-statistic, p-value, and Cohen's d effect size.
        """
        # Remove NaN values
        g1 = group1[~np.isnan(group1)]
        g2 = group2[~np.isnan(group2)]

        if len(g1) < 2 or len(g2) < 2:
            logger.warning(f"Insufficient data for t-test: {label1}(n={len(g1)}), {label2}(n={len(g2)})")
            return None

        # Welch's t-test
        t_stat, p_value = stats.ttest_ind(g1, g2, equal_var=False)

        # Cohen's d effect size
        mean_diff = g1.mean() - g2.mean()
        pooled_std = np.sqrt((g1.std()**2 + g2.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0

        result = {
            'label1': label1,
            'label2': label2,
            'n1': len(g1),
            'n2': len(g2),
            'mean1': g1.mean(),
            'mean2': g2.mean(),
            'std1': g1.std(),
            'std2': g2.std(),
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant_005': p_value < 0.05,
            'significant_001': p_value < 0.01,
            'significant_0001': p_value < 0.001
        }

        logger.info(f"Welch's t-test ({label1} vs {label2}): t={t_stat:.3f}, p={p_value:.4f}, d={cohens_d:.3f}")
        return result

    def pre_post_dencun_comparison(self, eth_daily: pd.DataFrame, 
                                    dencun_date: str = "2024-03-13") -> Dict:
        """
        Compare pre- and post-Dencun periods for Ethereum.
        Tests CV, DelayFreq, Volume Elasticity, and BSI.
        """
        dencun = pd.to_datetime(dencun_date)

        pre = eth_daily[eth_daily['date'] < dencun]
        post = eth_daily[eth_daily['date'] >= dencun]

        logger.info(f"Pre-Dencun: {len(pre)} days, Post-Dencun: {len(post)} days")

        results = {}
        metrics = ['cv', 'delay_freq', 'volume_elasticity', 'bsi_score']

        for metric in metrics:
            if metric not in eth_daily.columns:
                logger.warning(f"Metric '{metric}' not found in data")
                continue

            result = self.welch_ttest(
                pre[metric].dropna().values,
                post[metric].dropna().values,
                label1=f"Pre-Dencun {metric}",
                label2=f"Post-Dencun {metric}"
            )
            if result:
                results[metric] = result

        return results

    def cross_chain_comparison(self, eth_daily: pd.DataFrame, 
                                poly_daily: pd.DataFrame) -> Dict:
        """
        Compare Ethereum and Polygon stability metrics.
        """
        results = {}
        metrics = ['cv', 'delay_freq', 'volume_elasticity']

        # Add BSI if available
        if 'bsi_score' in eth_daily.columns and 'bsi_score' in poly_daily.columns:
            metrics.append('bsi_score')

        for metric in metrics:
            if metric not in eth_daily.columns or metric not in poly_daily.columns:
                continue

            result = self.welch_ttest(
                eth_daily[metric].dropna().values,
                poly_daily[metric].dropna().values,
                label1=f"Ethereum {metric}",
                label2=f"Polygon {metric}"
            )
            if result:
                results[metric] = result

        return results

    def pearson_correlation_fisher(self, x: np.ndarray, y: np.ndarray,
                                    label: str = "") -> Dict:
        """
        Compute Pearson correlation with Fisher z-transformation for CI.
        """
        # Remove NaN
        valid_mask = ~(np.isnan(x) | np.isnan(y))
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        if len(x_valid) < 5:
            logger.warning(f"Insufficient data for correlation: {label}")
            return None

        # Pearson correlation
        r, p_value = stats.pearsonr(x_valid, y_valid)

        # Fisher z-transformation for confidence interval
        z = np.arctanh(r)
        se = 1 / np.sqrt(len(x_valid) - 3)
        z_lower = z - 1.96 * se
        z_upper = z + 1.96 * se

        # Transform back to r scale
        ci_lower = np.tanh(z_lower)
        ci_upper = np.tanh(z_upper)

        result = {
            'label': label,
            'n': len(x_valid),
            'pearson_r': r,
            'r_squared': r**2,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'significant_005': p_value < 0.05,
            'significant_001': p_value < 0.01
        }

        logger.info(f"Pearson r ({label}): r={r:.3f}, 95% CI [{ci_lower:.3f}, {ci_upper:.3f}], p={p_value:.4f}")
        return result

    def volume_variance_correlation(self, eth_daily: pd.DataFrame,
                                     poly_daily: pd.DataFrame,
                                     dencun_date: str = "2024-03-13") -> Dict:
        """
        Compute volume-variance correlations for all three groups:
        Ethereum pre-Dencun, Ethereum post-Dencun, Polygon.
        """
        dencun = pd.to_datetime(dencun_date)

        results = {}

        # Ethereum pre-Dencun
        pre = eth_daily[eth_daily['date'] < dencun]
        if len(pre) > 5 and 'cv' in pre.columns:
            result = self.pearson_correlation_fisher(
                pre['tx_count'].dropna().values,
                pre['cv'].dropna().values,
                label="Ethereum Pre-Dencun: Volume vs CV"
            )
            if result:
                results['eth_pre'] = result

        # Ethereum post-Dencun
        post = eth_daily[eth_daily['date'] >= dencun]
        if len(post) > 5 and 'cv' in post.columns:
            result = self.pearson_correlation_fisher(
                post['tx_count'].dropna().values,
                post['cv'].dropna().values,
                label="Ethereum Post-Dencun: Volume vs CV"
            )
            if result:
                results['eth_post'] = result

        # Polygon
        if len(poly_daily) > 5 and 'cv' in poly_daily.columns:
            result = self.pearson_correlation_fisher(
                poly_daily['tx_count'].dropna().values,
                poly_daily['cv'].dropna().values,
                label="Polygon: Volume vs CV"
            )
            if result:
                results['polygon'] = result

        return results

    def bsi_fork_correlation(self, bsi_scores: pd.DataFrame,
                              fork_rates: pd.DataFrame) -> Dict:
        """
        Correlate BSI with fork/uncle rates for validation.
        """
        merged = pd.merge(bsi_scores, fork_rates, on='date', how='inner')

        if len(merged) < 5:
            logger.warning("Insufficient overlapping data for BSI-fork correlation")
            return None

        result = self.pearson_correlation_fisher(
            merged['bsi_score'].values,
            merged['fork_rate'].values,
            label="BSI vs Fork Rate"
        )
        return result

    def kfold_time_series_cv(self, bsi_scores: pd.DataFrame, 
                              n_folds: int = 5) -> pd.DataFrame:
        """
        K-fold time-series cross-validation using expanding windows.
        
        Fold 1: Train on first 60%, test on next 10%
        Fold 2: Train on first 70%, test on next 10%
        ...
        """
        scores = bsi_scores['bsi_score'].dropna().values
        n = len(scores)

        fold_size = int(n * 0.1)  # Each test fold = 10% of data
        results = []

        for fold in range(1, n_folds):
            train_end = int(n * (0.5 + fold * 0.1))  # 60%, 70%, 80%, 90%
            test_start = train_end
            test_end = min(test_start + fold_size, n)

            if test_start >= n or test_end > n:
                break

            train = scores[:train_end]
            test = scores[test_start:test_end]

            if len(test) < 2:
                continue

            # Simple autoregressive prediction: use last training value as prediction
            # In practice, you'd use ARIMA or similar
            prediction = train[-1]  # Naive forecast

            rmse = np.sqrt(np.mean((test - prediction) ** 2))
            mae = np.mean(np.abs(test - prediction))

            results.append({
                'fold': fold,
                'train_size': len(train),
                'test_size': len(test),
                'rmse': rmse,
                'mae': mae
            })

            logger.info(f"Fold {fold}: train={len(train)}, test={len(test)}, "
                         f"RMSE={rmse:.2f}, MAE={mae:.2f}")

        results_df = pd.DataFrame(results)

        # Add average row
        if len(results_df) > 0:
            avg = {
                'fold': 'Average',
                'train_size': '-',
                'test_size': '-',
                'rmse': results_df['rmse'].mean(),
                'mae': results_df['mae'].mean()
            }
            results_df = pd.concat([results_df, pd.DataFrame([avg])], ignore_index=True)

        return results_df

    def event_study_regression(self, eth_daily: pd.DataFrame,
                                dencun_date: str = "2024-03-13") -> Dict:
        """
        Event-study regression: BSI_component = α + β1*PostDencun + β2*MEV_Spike + β3*Congestion + ε
        """
        from numpy.polynomial.polynomial import polyfit

        dencun = pd.to_datetime(dencun_date)
        df = eth_daily.copy()

        # Create dummy variables
        df['post_dencun'] = (df['date'] >= dencun).astype(int)

        # Congestion dummy: top 10% daily transactions
        tx_threshold = df['tx_count'].quantile(0.9)
        df['congestion'] = (df['tx_count'] >= tx_threshold).astype(int)

        # MEV spike dummy: top 10% base fee
        if 'mean_base_fee' in df.columns:
            fee_threshold = df['mean_base_fee'].quantile(0.9)
            df['mev_spike'] = (df['mean_base_fee'] >= fee_threshold).astype(int)
        else:
            df['mev_spike'] = 0

        results = {}
        dependent_vars = ['cv', 'delay_freq', 'volume_elasticity']

        for dep_var in dependent_vars:
            if dep_var not in df.columns:
                continue

            valid = df.dropna(subset=[dep_var, 'post_dencun', 'congestion', 'mev_spike'])
            if len(valid) < 10:
                continue

            # OLS regression using numpy
            X = valid[['post_dencun', 'mev_spike', 'congestion']].values
            X = np.column_stack([np.ones(len(X)), X])  # Add intercept
            y = valid[dep_var].values

            try:
                coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
                y_pred = X @ coeffs
                residuals = y - y_pred

                # R-squared
                ss_res = np.sum(residuals**2)
                ss_tot = np.sum((y - y.mean())**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                results[dep_var] = {
                    'intercept': coeffs[0],
                    'beta_post_dencun': coeffs[1],
                    'beta_mev_spike': coeffs[2],
                    'beta_congestion': coeffs[3],
                    'r_squared': r_squared,
                    'n_observations': len(valid)
                }

                logger.info(f"Event-study ({dep_var}): β1(Dencun)={coeffs[1]:.4f}, R²={r_squared:.3f}")

            except np.linalg.LinAlgError:
                logger.warning(f"Regression failed for {dep_var}")

        return results

    def full_analysis(self):
        """Run the complete statistical analysis pipeline."""
        logger.info("Starting full statistical analysis...")

        # Load data
        eth_daily = self.load_daily_stats("eth")
        poly_daily = self.load_daily_stats("polygon")
        eth_bsi = self.load_bsi_scores("eth")
        poly_bsi = self.load_bsi_scores("polygon")

        all_results = {}

        # RQ1: Pre-post Dencun comparison
        logger.info("\n=== RQ1: Dencun Impact ===")
        # Merge BSI scores with daily stats
        eth_full = pd.merge(eth_daily, eth_bsi[['date', 'bsi_score', 'volume_elasticity']], 
                            on='date', how='left', suffixes=('', '_bsi'))
        rq1_results = self.pre_post_dencun_comparison(eth_full)
        all_results['rq1'] = rq1_results

        # RQ2: Volume-variance correlations
        logger.info("\n=== RQ2: Volume-Variance Relationship ===")
        rq2_results = self.volume_variance_correlation(eth_daily, poly_daily)
        all_results['rq2'] = rq2_results

        # RQ3: BSI validation
        logger.info("\n=== RQ3: BSI Validation ===")

        # Cross-chain BSI comparison
        cross_chain = self.cross_chain_comparison(eth_bsi, poly_bsi)
        all_results['cross_chain'] = cross_chain

        # K-fold CV
        if not eth_bsi.empty:
            cv_results = self.kfold_time_series_cv(eth_bsi)
            all_results['kfold_cv'] = cv_results

        # Event-study regression
        event_study = self.event_study_regression(eth_full)
        all_results['event_study'] = event_study

        # Save all results
        self._save_results(all_results)

        return all_results

    def _save_results(self, results: Dict):
        """Save all statistical results to CSV files."""
        import os
        os.makedirs(f"{self.data_path}/stats", exist_ok=True)

        # Save each result category
        for key, value in results.items():
            if isinstance(value, pd.DataFrame):
                value.to_csv(f"{self.data_path}/stats/{key}.csv", index=False)
            elif isinstance(value, dict):
                # Convert nested dicts to DataFrames
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, dict):
                        df = pd.DataFrame([subvalue])
                        df.to_csv(f"{self.data_path}/stats/{key}_{subkey}.csv", index=False)

        logger.info(f"Statistical results saved to {self.data_path}/stats/")


def main():
    """Main entry point for statistical analysis."""
    analyzer = StatisticalAnalyzer()
    results = analyzer.full_analysis()

    print("\n" + "="*60)
    print("STATISTICAL ANALYSIS COMPLETE")
    print("="*60)

    if 'rq1' in results:
        print("\n--- RQ1: Dencun Impact ---")
        for metric, result in results['rq1'].items():
            sig = "***" if result['significant_0001'] else "**" if result['significant_001'] else "*" if result['significant_005'] else "ns"
            print(f"  {metric}: t={result['t_statistic']:.3f}, p={result['p_value']:.4f} {sig}, d={result['cohens_d']:.3f}")

    if 'rq2' in results:
        print("\n--- RQ2: Volume-Variance Correlation ---")
        for group, result in results['rq2'].items():
            print(f"  {group}: r={result['pearson_r']:.3f}, 95% CI [{result['ci_lower']:.3f}, {result['ci_upper']:.3f}]")


if __name__ == "__main__":
    main()

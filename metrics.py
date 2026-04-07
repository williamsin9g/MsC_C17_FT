"""
metrics.py
BSI (Block Stability Index) computation module.
Calculates CV, DelayFreq, Volume Elasticity, and composite BSI with PCA weights.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BSIComputer:
    """Computes Block Stability Index from daily statistics."""

    def __init__(self, data_path: str = "./data/processed"):
        self.data_path = data_path
        self.scaler = MinMaxScaler()
        self.pca = PCA(n_components=3)
        self.weights = None
        self.explained_variance = None
        self.component_stats = {}

    def load_daily_stats(self, chain: str) -> pd.DataFrame:
        """Load daily statistics for a chain."""
        filepath = f"{self.data_path}/{chain}_daily_stats.csv"
        df = pd.read_csv(filepath, parse_dates=['date'])
        df = df.sort_values('date').reset_index(drop=True)
        logger.info(f"Loaded {len(df)} days of data for {chain}")
        return df

    def compute_volume_elasticity(self, df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
        """
        Compute transaction-volume elasticity using rolling regression.
        
        Volume elasticity = |slope of CV regressed on daily TxVolume| 
        over a rolling 7-day window.
        """
        df = df.copy()

        # Rolling mean for CV and tx_count
        df['cv_rolling'] = df['cv'].rolling(window=window, min_periods=3).mean()
        df['tx_vol_rolling'] = df['tx_count'].rolling(window=window, min_periods=3).mean()

        # Calculate rolling elasticity using linear regression
        elasticity = []
        for i in range(len(df)):
            if i < window - 1:
                elasticity.append(np.nan)
                continue

            cv_window = df['cv'].iloc[i - window + 1:i + 1].values
            tx_window = df['tx_count'].iloc[i - window + 1:i + 1].values

            # Remove NaN values
            valid_mask = ~(np.isnan(cv_window) | np.isnan(tx_window))
            if valid_mask.sum() < 3:
                elasticity.append(np.nan)
                continue

            cv_valid = cv_window[valid_mask]
            tx_valid = tx_window[valid_mask]

            # Linear regression: CV = alpha + beta * TxVolume
            try:
                # Normalize for stable regression
                tx_mean = tx_valid.mean()
                tx_std = tx_valid.std()
                cv_mean = cv_valid.mean()
                cv_std = cv_valid.std()

                if tx_std == 0 or cv_std == 0:
                    elasticity.append(0)
                    continue

                # Pearson correlation * (cv_std / tx_std) = slope
                correlation = np.corrcoef(tx_valid, cv_valid)[0, 1]
                slope = correlation * (cv_std / tx_std)

                elasticity.append(abs(slope))
            except (ValueError, FloatingPointError):
                elasticity.append(np.nan)

        df['volume_elasticity'] = elasticity

        logger.info(f"Volume elasticity computed: mean={df['volume_elasticity'].mean():.6f}, "
                     f"median={df['volume_elasticity'].median():.6f}")

        return df

    def prepare_bsi_components(self, eth_df: pd.DataFrame, poly_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepare the three BSI components for both chains.
        Returns DataFrames with normalized components.
        """
        # Compute volume elasticity for both chains
        eth_df = self.compute_volume_elasticity(eth_df)
        poly_df = self.compute_volume_elasticity(poly_df)

        # Extract components
        components_eth = eth_df[['date', 'cv', 'delay_freq', 'volume_elasticity']].copy()
        components_eth['chain'] = 'eth'

        components_poly = poly_df[['date', 'cv', 'delay_freq', 'volume_elasticity']].copy()
        components_poly['chain'] = 'polygon'

        # Combine for normalization
        combined = pd.concat([components_eth, components_poly], ignore_index=True)

        # Drop rows with NaN in any component
        valid_rows = combined.dropna(subset=['cv', 'delay_freq', 'volume_elasticity'])
        logger.info(f"Valid rows for PCA: {len(valid_rows)} (dropped {len(combined) - len(valid_rows)} with NaN)")

        # Min-max normalization to [0, 1]
        component_cols = ['cv', 'delay_freq', 'volume_elasticity']
        self.scaler.fit(valid_rows[component_cols])
        combined.loc[valid_rows.index, ['cv_norm', 'delay_norm', 'elasticity_norm']] = \
            self.scaler.transform(valid_rows[component_cols])

        # Store component statistics
        for col in component_cols:
            self.component_stats[col] = {
                'min': valid_rows[col].min(),
                'max': valid_rows[col].max(),
                'mean': valid_rows[col].mean(),
                'std': valid_rows[col].std()
            }

        logger.info("BSI components prepared and normalized")
        return combined[combined['chain'] == 'eth'].copy(), \
               combined[combined['chain'] == 'polygon'].copy()

    def fit_pca(self, combined_components: pd.DataFrame) -> Dict:
        """
        Fit PCA on the combined normalized components.
        Returns PCA results including weights and explained variance.
        """
        valid_data = combined_components.dropna(subset=['cv_norm', 'delay_norm', 'elasticity_norm'])

        X = valid_data[['cv_norm', 'delay_norm', 'elasticity_norm']].values

        self.pca.fit(X)

        # Extract PC1 loadings
        pc1_loadings = np.abs(self.pca.components_[0])

        # Normalize loadings to sum to 1 (these are the BSI weights)
        self.weights = pc1_loadings / pc1_loadings.sum()
        self.explained_variance = self.pca.explained_variance_ratio_

        results = {
            'weights': {
                'w1_cv': self.weights[0],
                'w2_delay': self.weights[1],
                'w3_elasticity': self.weights[2]
            },
            'explained_variance': {
                'pc1': self.explained_variance[0],
                'pc2': self.explained_variance[1],
                'pc3': self.explained_variance[2],
                'pc1_total': self.explained_variance[0]
            },
            'loadings': {
                'cv': self.pca.components_[0][0],
                'delay_freq': self.pca.components_[0][1],
                'volume_elasticity': self.pca.components_[0][2]
            }
        }

        logger.info(f"PCA fitted: PC1 explains {self.explained_variance[0]*100:.1f}% of variance")
        logger.info(f"Weights: w1(CV)={self.weights[0]:.3f}, w2(Delay)={self.weights[1]:.3f}, "
                     f"w3(Elasticity)={self.weights[2]:.3f}")

        return results

    def compute_bsi(self, df: pd.DataFrame, weights: Optional[Dict] = None) -> pd.DataFrame:
        """
        Compute BSI score for each day.
        
        BSI_d = w1 * CV_norm + w2 * DelayFreq_norm + w3 * Elasticity_norm
        Scaled to 0-100 (lower = better stability)
        """
        df = df.copy()

        if weights is None:
            if self.weights is None:
                raise ValueError("PCA not fitted. Call fit_pca() first or provide weights.")
            w1, w2, w3 = self.weights
        else:
            w1 = weights['w1_cv']
            w2 = weights['w2_delay']
            w3 = weights['w3_elasticity']

        # Compute raw BSI
        df['bsi_raw'] = (
            w1 * df['cv_norm'] +
            w2 * df['delay_norm'] +
            w3 * df['elasticity_norm']
        )

        # Scale to 0-100
        df['bsi_score'] = df['bsi_raw'] * 100

        # Store weights used
        df['w1'] = w1
        df['w2'] = w2
        df['w3'] = w3

        logger.info(f"BSI computed: mean={df['bsi_score'].mean():.1f}, "
                     f"median={df['bsi_score'].median():.1f}, "
                     f"std={df['bsi_score'].std():.1f}")

        return df

    def sensitivity_analysis(self, df: pd.DataFrame, perturbation: float = 0.1) -> pd.DataFrame:
        """
        Perform sensitivity analysis by adjusting weights ±perturbation.
        Default perturbation = 10%.
        """
        results = []

        base_weights = {
            'w1_cv': self.weights[0],
            'w2_delay': self.weights[1],
            'w3_elasticity': self.weights[2]
        }

        # Base case
        base_bsi = self.compute_bsi(df, base_weights)

        # Perturb each weight
        for i, key in enumerate(['w1_cv', 'w2_delay', 'w3_elasticity']):
            for direction in [-1, 1]:
                perturbed = base_weights.copy()
                perturbed[key] = base_weights[key] * (1 + direction * perturbation)

                # Renormalize to sum to 1
                total = sum(perturbed.values())
                perturbed = {k: v / total for k, v in perturbed.items()}

                perturbed_bsi = self.compute_bsi(df, perturbed)

                max_change = (perturbed_bsi['bsi_score'] - base_bsi['bsi_score']).abs().max()

                # Count classification changes (above/below median)
                median_bsi = base_bsi['bsi_score'].median()
                base_class = base_bsi['bsi_score'] > median_bsi
                pert_class = perturbed_bsi['bsi_score'] > median_bsi
                class_changes = (base_class != pert_class).sum()

                results.append({
                    'weight_perturbed': key,
                    'direction': '+' if direction > 0 else '-',
                    'perturbation': perturbation,
                    'max_bsi_change': max_change,
                    'classification_changes': class_changes,
                    'total_days': len(df)
                })

        return pd.DataFrame(results)


def main():
    """Main entry point for BSI computation."""
    computer = BSIComputer()

    # Load data
    eth_df = computer.load_daily_stats("eth")
    poly_df = computer.load_daily_stats("polygon")

    if eth_df.empty or poly_df.empty:
        logger.error("No data found. Run processor.py first.")
        return

    # Prepare components
    eth_components, poly_components = computer.prepare_bsi_components(eth_df, poly_df)

    # Fit PCA on combined data
    combined = pd.concat([eth_components, poly_components], ignore_index=True)
    pca_results = computer.fit_pca(combined)

    print("\n=== PCA Results ===")
    print(f"PC1 explained variance: {pca_results['explained_variance']['pc1_total']*100:.1f}%")
    print(f"Weights: w1(CV)={pca_results['weights']['w1_cv']:.3f}, "
          f"w2(Delay)={pca_results['weights']['w2_delay']:.3f}, "
          f"w3(Elasticity)={pca_results['weights']['w3_elasticity']:.3f}")

    # Compute BSI
    eth_bsi = computer.compute_bsi(eth_components)
    poly_bsi = computer.compute_bsi(poly_components)

    # Print summary
    print("\n=== BSI Scores ===")
    print(f"Ethereum: mean={eth_bsi['bsi_score'].mean():.1f}, std={eth_bsi['bsi_score'].std():.1f}")
    print(f"Polygon:  mean={poly_bsi['bsi_score'].mean():.1f}, std={poly_bsi['bsi_score'].std():.1f}")

    # Sensitivity analysis
    sensitivity = computer.sensitivity_analysis(combined)
    print("\n=== Sensitivity Analysis ===")
    print(sensitivity.to_string(index=False))

    # Save results
    eth_bsi.to_csv("./data/processed/eth_bsi_scores.csv", index=False)
    poly_bsi.to_csv("./data/processed/polygon_bsi_scores.csv", index=False)
    sensitivity.to_csv("./data/processed/sensitivity_analysis.csv", index=False)

    logger.info("BSI computation complete. Results saved to ./data/processed/")


if __name__ == "__main__":
    main()

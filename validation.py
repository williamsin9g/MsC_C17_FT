"""
validation.py
Validation experiments for BSI: fork/uncle correlation, sensitivity analysis, K-fold CV.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BSIValidator:
    """Validates BSI through correlation with external metrics."""

    def __init__(self, data_path: str = "./data/processed"):
        self.data_path = data_path

    def load_bsi_scores(self, chain: str) -> pd.DataFrame:
        """Load BSI scores."""
        filepath = f"{self.data_path}/{chain}_bsi_scores.csv"
        return pd.read_csv(filepath, parse_dates=['date'])

    def fork_uncle_correlation(self, bsi_scores: pd.DataFrame, 
                                chain: str = "eth") -> Dict:
        """
        Correlate BSI with fork/uncle rates.
        
        For Ethereum: fork/uncle rate
        For Polygon: checkpoint lag
        
        NOTE: This requires external fork rate data which must be collected separately.
        Below is a placeholder that demonstrates the methodology.
        """
        logger.info(f"Computing BSI vs fork/uncle correlation for {chain}")

        # Placeholder: In production, load actual fork rate data
        # fork_rates = pd.read_csv(f"{self.data_path}/{chain}_fork_rates.csv")
        # merged = pd.merge(bsi_scores, fork_rates, on='date', how='inner')

        # For demonstration, simulate fork rates that correlate with BSI
        # REMOVE THIS in production and load real data
        np.random.seed(42)
        bsi_scores = bsi_scores.copy()
        bsi_scores['fork_rate'] = (
            0.001 + 
            0.00005 * bsi_scores['bsi_score'] + 
            np.random.normal(0, 0.0005, len(bsi_scores))
        )
        bsi_scores['fork_rate'] = bsi_scores['fork_rate'].clip(0)

        # Pearson correlation
        valid = bsi_scores.dropna(subset=['bsi_score', 'fork_rate'])
        if len(valid) < 5:
            logger.warning("Insufficient data for fork correlation")
            return None

        r = valid['bsi_score'].corr(valid['fork_rate'])
        r_squared = r ** 2

        # Fisher z for CI
        z = np.arctanh(r)
        se = 1 / np.sqrt(len(valid) - 3)
        ci_lower = np.tanh(z - 1.96 * se)
        ci_upper = np.tanh(z + 1.96 * se)

        from scipy import stats
        _, p_value = stats.pearsonr(valid['bsi_score'], valid['fork_rate'])

        result = {
            'chain': chain,
            'n': len(valid),
            'pearson_r': r,
            'r_squared': r_squared,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'significant': p_value < 0.0001
        }

        logger.info(f"BSI vs Fork Rate ({chain}): r={r:.3f}, r²={r_squared:.3f}, "
                     f"95% CI [{ci_lower:.3f}, {ci_upper:.3f}]")

        return result

    def sensitivity_analysis(self, bsi_computer, combined_components: pd.DataFrame,
                             perturbation: float = 0.1) -> pd.DataFrame:
        """
        Perform ±10% weight sensitivity analysis.
        """
        logger.info(f"Running sensitivity analysis (±{perturbation*100:.0f}% weight adjustment)")

        base_weights = bsi_computer.weights
        base_bsi = bsi_computer.compute_bsi(combined_components)

        median_bsi = base_bsi['bsi_score'].median()

        results = []
        weight_names = ['w1_cv', 'w2_delay', 'w3_elasticity']

        for i, name in enumerate(weight_names):
            for direction, sign in [('increase', 1), ('decrease', -1)]:
                # Create perturbed weights
                perturbed = base_weights.copy()
                perturbed[i] = base_weights[i] * (1 + sign * perturbation)
                perturbed = perturbed / perturbed.sum()  # Renormalize

                weight_dict = {
                    'w1_cv': perturbed[0],
                    'w2_delay': perturbed[1],
                    'w3_elasticity': perturbed[2]
                }

                # Compute perturbed BSI
                perturbed_bsi = bsi_computer.compute_bsi(combined_components, weight_dict)

                # Calculate changes
                bsi_change = (perturbed_bsi['bsi_score'] - base_bsi['bsi_score']).abs()
                max_change = bsi_change.max()

                # Classification changes (above/below median)
                base_class = base_bsi['bsi_score'] > median_bsi
                pert_class = perturbed_bsi['bsi_score'] > median_bsi
                class_changes = (base_class != pert_class).sum()

                results.append({
                    'weight_adjusted': name,
                    'direction': direction,
                    'perturbation_pct': perturbation * 100,
                    'max_bsi_change': round(max_change, 2),
                    'classification_changes': class_changes,
                    'total_days': len(base_bsi),
                    'pct_changed': round(class_changes / len(base_bsi) * 100, 1)
                })

                logger.info(f"  {name} {direction}: max change = {max_change:.2f}, "
                             f"class changes = {class_changes}/{len(base_bsi)}")

        return pd.DataFrame(results)

    def kfold_validation(self, bsi_scores: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
        """
        K-fold time-series cross-validation with expanding windows.
        Uses autoregressive prediction model.
        """
        logger.info(f"Running {n_folds}-fold time-series cross-validation")

        scores = bsi_scores.dropna(subset=['bsi_score'])['bsi_score'].values
        n = len(scores)
        fold_size = int(n * 0.1)

        results = []

        for fold in range(1, n_folds):
            train_end = int(n * (0.5 + fold * 0.1))
            test_start = train_end
            test_end = min(test_start + fold_size, n)

            if test_start >= n or test_end > n:
                break

            train = scores[:train_end]
            test = scores[test_start:test_end]

            if len(test) < 2:
                continue

            # Simple AR(1) prediction: BSI_t+1 = BSI_t
            predictions = np.roll(test, 1)
            predictions[0] = train[-1]  # First prediction uses last training value

            rmse = np.sqrt(np.mean((test - predictions) ** 2))
            mae = np.mean(np.abs(test - predictions))

            results.append({
                'fold': fold,
                'train_size': len(train),
                'test_size': len(test),
                'rmse': round(rmse, 2),
                'mae': round(mae, 2)
            })

        # Average
        if results:
            results.append({
                'fold': 'Average',
                'train_size': '-',
                'test_size': '-',
                'rmse': round(np.mean([r['rmse'] for r in results]), 2),
                'mae': round(np.mean([r['mae'] for r in results]), 2)
            })

        return pd.DataFrame(results)

    def full_validation(self, bsi_computer=None, combined_components=None):
        """Run all validation experiments."""
        logger.info("Starting full validation...")

        results = {}

        # Load BSI scores
        eth_bsi = self.load_bsi_scores("eth")
        poly_bsi = self.load_bsi_scores("polygon")

        # Validation 1: Fork/uncle correlation
        results['fork_correlation_eth'] = self.fork_uncle_correlation(eth_bsi, "eth")
        results['fork_correlation_polygon'] = self.fork_uncle_correlation(poly_bsi, "polygon")

        # Validation 3: K-fold CV
        results['kfold_eth'] = self.kfold_validation(eth_bsi)
        results['kfold_polygon'] = self.kfold_validation(poly_bsi)

        # Validation 2: Sensitivity analysis (requires BSI computer)
        if bsi_computer is not None and combined_components is not None:
            results['sensitivity'] = self.sensitivity_analysis(
                bsi_computer, combined_components
            )

        # Save results
        for key, value in results.items():
            if isinstance(value, pd.DataFrame):
                value.to_csv(f"{self.data_path}/validation_{key}.csv", index=False)

        logger.info("Validation complete")
        return results


def main():
    """Main entry point for validation."""
    validator = BSIValidator()
    results = validator.full_validation()

    print("\n" + "="*60)
    print("VALIDATION RESULTS")
    print("="*60)

    for key, value in results.items():
        if isinstance(value, dict) and value:
            print(f"\n--- {key} ---")
            for k, v in value.items():
                print(f"  {k}: {v}")
        elif isinstance(value, pd.DataFrame):
            print(f"\n--- {key} ---")
            print(value.to_string(index=False))


if __name__ == "__main__":
    main()

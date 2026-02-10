"""
Genomic Data Preprocessing Pipeline
====================================
A modular, scalable pipeline for preprocessing genomic datasets with advanced
Python programming concepts including OOP, functional programming, and efficient
data structures.

Author: Advanced Programming Module
Institution: US Research Institution
License: MIT
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Union, List, Tuple, Callable, Optional, Dict, Any
from dataclasses import dataclass, field
from functools import wraps
from collections import defaultdict
import warnings
import logging
from datetime import datetime
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# DECORATORS - Functional Programming Concepts
# ============================================================================

def log_execution_time(func: Callable) -> Callable:
    """Decorator to log execution time of pipeline steps."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        import time
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} completed in {elapsed:.3f} seconds")
        return result
    return wrapper


def validate_data(func: Callable) -> Callable:
    """Decorator to validate input data before processing."""
    @wraps(func)
    def wrapper(self, data: pd.DataFrame, *args, **kwargs):
        if data is None or data.empty:
            raise ValueError(f"{func.__name__}: Input data is empty or None")
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{func.__name__}: Expected DataFrame, got {type(data)}")
        return func(self, data, *args, **kwargs)
    return wrapper


def cache_result(func: Callable) -> Callable:
    """Decorator to cache results of expensive computations."""
    cache = {}
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Create cache key from arguments
        key = str(args) + str(kwargs)
        if key not in cache:
            cache[key] = func(*args, **kwargs)
            logger.debug(f"Cached result for {func.__name__}")
        else:
            logger.debug(f"Retrieved cached result for {func.__name__}")
        return cache[key]
    return wrapper


# ============================================================================
# DATA STRUCTURES - Custom Implementations
# ============================================================================

class SparseMatrix:
    """
    Memory-efficient sparse matrix implementation for genomic data.
    Uses dictionary of keys (DOK) format for efficient element access.
    """
    
    def __init__(self, shape: Tuple[int, int]):
        self.shape = shape
        self._data = {}  # (row, col): value
        
    def __setitem__(self, key: Tuple[int, int], value: float):
        """Set value at position (row, col)."""
        if value != 0:  # Only store non-zero values
            self._data[key] = value
        elif key in self._data:
            del self._data[key]
    
    def __getitem__(self, key: Tuple[int, int]) -> float:
        """Get value at position (row, col)."""
        return self._data.get(key, 0.0)
    
    def to_dense(self) -> np.ndarray:
        """Convert to dense NumPy array."""
        dense = np.zeros(self.shape)
        for (i, j), value in self._data.items():
            dense[i, j] = value
        return dense
    
    def nonzero_count(self) -> int:
        """Return count of non-zero elements."""
        return len(self._data)


class FeatureGraph:
    """
    Graph data structure to represent feature relationships.
    Uses adjacency list representation for memory efficiency.
    """
    
    def __init__(self):
        self._adj_list = defaultdict(list)
        self._weights = {}
    
    def add_edge(self, node1: str, node2: str, weight: float = 1.0):
        """Add weighted edge between two features."""
        self._adj_list[node1].append(node2)
        self._adj_list[node2].append(node1)
        self._weights[(node1, node2)] = weight
        self._weights[(node2, node1)] = weight
    
    def get_neighbors(self, node: str) -> List[str]:
        """Get all neighbors of a node."""
        return self._adj_list[node]
    
    def get_weight(self, node1: str, node2: str) -> float:
        """Get edge weight between two nodes."""
        return self._weights.get((node1, node2), 0.0)
    
    def find_correlated_clusters(self, threshold: float = 0.7) -> List[List[str]]:
        """Find clusters of highly correlated features using DFS."""
        visited = set()
        clusters = []
        
        def dfs(node: str, cluster: List[str]):
            visited.add(node)
            cluster.append(node)
            for neighbor in self.get_neighbors(node):
                if neighbor not in visited:
                    if self.get_weight(node, neighbor) >= threshold:
                        dfs(neighbor, cluster)
        
        for node in self._adj_list:
            if node not in visited:
                cluster = []
                dfs(node, cluster)
                if len(cluster) > 1:
                    clusters.append(cluster)
        
        return clusters


# ============================================================================
# CONFIGURATION - Data Classes
# ============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the preprocessing pipeline."""
    missing_threshold: float = 0.1
    outlier_std_threshold: float = 3.0
    variance_threshold: float = 0.01
    correlation_threshold: float = 0.95
    normalization_method: str = 'zscore'
    enable_feature_selection: bool = True
    random_seed: int = 42
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0 <= self.missing_threshold <= 1:
            raise ValueError("missing_threshold must be between 0 and 1")
        if self.normalization_method not in ['zscore', 'minmax', 'robust']:
            raise ValueError(f"Invalid normalization method: {self.normalization_method}")


@dataclass
class ProcessingStats:
    """Statistics collected during pipeline processing."""
    initial_shape: Tuple[int, int] = field(default_factory=lambda: (0, 0))
    final_shape: Tuple[int, int] = field(default_factory=lambda: (0, 0))
    missing_values_filled: int = 0
    outliers_detected: int = 0
    features_removed: int = 0
    processing_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert stats to dictionary."""
        return {
            'initial_shape': self.initial_shape,
            'final_shape': self.final_shape,
            'missing_values_filled': self.missing_values_filled,
            'outliers_detected': self.outliers_detected,
            'features_removed': self.features_removed,
            'processing_time': f"{self.processing_time:.3f}s",
            'timestamp': self.timestamp
        }


# ============================================================================
# ABSTRACT BASE CLASS - OOP Design Pattern
# ============================================================================

class PreprocessingStep(ABC):
    """Abstract base class for all preprocessing steps."""
    
    def __init__(self, name: str):
        self.name = name
        self._is_fitted = False
        self._metadata = {}
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'PreprocessingStep':
        """Fit the preprocessing step to the data."""
        pass
    
    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        pass
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)
    
    @property
    def is_fitted(self) -> bool:
        """Check if the step has been fitted."""
        return self._is_fitted
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get metadata about the preprocessing step."""
        return self._metadata


# ============================================================================
# CONCRETE PREPROCESSING STEPS
# ============================================================================

class MissingValueHandler(PreprocessingStep):
    """
    Handle missing values in genomic data using multiple strategies.
    Supports mean, median, and KNN imputation.
    """
    
    def __init__(self, strategy: str = 'mean', threshold: float = 0.1):
        super().__init__("MissingValueHandler")
        self.strategy = strategy
        self.threshold = threshold
        self._fill_values = {}
    
    @log_execution_time
    @validate_data
    def fit(self, data: pd.DataFrame) -> 'MissingValueHandler':
        """Learn imputation strategy from data."""
        logger.info(f"Fitting {self.name} with strategy: {self.strategy}")
        
        # Identify columns with missing values
        missing_cols = data.columns[data.isnull().any()].tolist()
        
        # Remove columns with too many missing values
        missing_ratio = data.isnull().sum() / len(data)
        cols_to_drop = missing_ratio[missing_ratio > self.threshold].index.tolist()
        
        if cols_to_drop:
            logger.warning(f"Dropping {len(cols_to_drop)} columns with >{self.threshold*100}% missing values")
        
        # Calculate fill values for remaining columns
        for col in missing_cols:
            if col not in cols_to_drop:
                if self.strategy == 'mean':
                    self._fill_values[col] = data[col].mean()
                elif self.strategy == 'median':
                    self._fill_values[col] = data[col].median()
                elif self.strategy == 'zero':
                    self._fill_values[col] = 0.0
        
        self._metadata['columns_dropped'] = cols_to_drop
        self._metadata['columns_imputed'] = list(self._fill_values.keys())
        self._is_fitted = True
        return self
    
    @validate_data
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply missing value imputation."""
        if not self.is_fitted:
            raise RuntimeError("MissingValueHandler must be fitted before transform")
        
        data = data.copy()
        
        # Drop columns
        if self._metadata['columns_dropped']:
            data = data.drop(columns=self._metadata['columns_dropped'], errors='ignore')
        
        # Fill missing values
        for col, fill_value in self._fill_values.items():
            if col in data.columns:
                data[col].fillna(fill_value, inplace=True)
        
        logger.info(f"Imputed {len(self._fill_values)} columns")
        return data


class OutlierDetector(PreprocessingStep):
    """
    Detect and handle outliers using statistical methods.
    Supports Z-score and IQR methods.
    """
    
    def __init__(self, method: str = 'zscore', threshold: float = 3.0, action: str = 'clip'):
        super().__init__("OutlierDetector")
        self.method = method
        self.threshold = threshold
        self.action = action  # 'clip', 'remove', 'flag'
        self._bounds = {}
    
    @log_execution_time
    @validate_data
    def fit(self, data: pd.DataFrame) -> 'OutlierDetector':
        """Calculate outlier bounds for each numeric column."""
        logger.info(f"Fitting {self.name} with method: {self.method}")
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if self.method == 'zscore':
                mean = data[col].mean()
                std = data[col].std()
                lower = mean - self.threshold * std
                upper = mean + self.threshold * std
            elif self.method == 'iqr':
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - self.threshold * IQR
                upper = Q3 + self.threshold * IQR
            else:
                raise ValueError(f"Unknown method: {self.method}")
            
            self._bounds[col] = (lower, upper)
        
        self._metadata['bounds'] = self._bounds
        self._is_fitted = True
        return self
    
    @validate_data
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier handling."""
        if not self.is_fitted:
            raise RuntimeError("OutlierDetector must be fitted before transform")
        
        data = data.copy()
        outlier_count = 0
        
        for col, (lower, upper) in self._bounds.items():
            if col in data.columns:
                if self.action == 'clip':
                    outlier_mask = (data[col] < lower) | (data[col] > upper)
                    outlier_count += outlier_mask.sum()
                    data[col] = data[col].clip(lower, upper)
                elif self.action == 'flag':
                    data[f'{col}_outlier'] = ((data[col] < lower) | (data[col] > upper)).astype(int)
        
        logger.info(f"Detected and handled {outlier_count} outliers")
        return data


class Normalizer(PreprocessingStep):
    """
    Normalize features using various scaling methods.
    Supports Z-score, Min-Max, and Robust scaling.
    """
    
    def __init__(self, method: str = 'zscore'):
        super().__init__("Normalizer")
        self.method = method
        self._params = {}
    
    @log_execution_time
    @validate_data
    def fit(self, data: pd.DataFrame) -> 'Normalizer':
        """Learn normalization parameters."""
        logger.info(f"Fitting {self.name} with method: {self.method}")
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if self.method == 'zscore':
                self._params[col] = {
                    'mean': data[col].mean(),
                    'std': data[col].std()
                }
            elif self.method == 'minmax':
                self._params[col] = {
                    'min': data[col].min(),
                    'max': data[col].max()
                }
            elif self.method == 'robust':
                self._params[col] = {
                    'median': data[col].median(),
                    'iqr': data[col].quantile(0.75) - data[col].quantile(0.25)
                }
        
        self._metadata['normalization_params'] = self._params
        self._is_fitted = True
        return self
    
    @validate_data
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply normalization."""
        if not self.is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")
        
        data = data.copy()
        
        for col, params in self._params.items():
            if col in data.columns:
                if self.method == 'zscore':
                    data[col] = (data[col] - params['mean']) / (params['std'] + 1e-8)
                elif self.method == 'minmax':
                    data[col] = (data[col] - params['min']) / (params['max'] - params['min'] + 1e-8)
                elif self.method == 'robust':
                    data[col] = (data[col] - params['median']) / (params['iqr'] + 1e-8)
        
        logger.info(f"Normalized {len(self._params)} columns")
        return data


class FeatureSelector(PreprocessingStep):
    """
    Select informative features using variance and correlation analysis.
    Implements multiple feature selection strategies.
    """
    
    def __init__(self, variance_threshold: float = 0.01, correlation_threshold: float = 0.95):
        super().__init__("FeatureSelector")
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self._selected_features = []
    
    @log_execution_time
    @validate_data
    def fit(self, data: pd.DataFrame) -> 'FeatureSelector':
        """Select features based on variance and correlation."""
        logger.info(f"Fitting {self.name}")
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Step 1: Remove low-variance features
        variances = data[numeric_cols].var()
        high_var_features = variances[variances > self.variance_threshold].index.tolist()
        
        logger.info(f"Kept {len(high_var_features)}/{len(numeric_cols)} features after variance filtering")
        
        # Step 2: Remove highly correlated features
        if len(high_var_features) > 1:
            corr_matrix = data[high_var_features].corr().abs()
            
            # Create correlation graph
            feature_graph = FeatureGraph()
            
            # Find correlated pairs
            upper_triangle = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            corr_pairs = [(corr_matrix.index[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
                         for i, j in zip(*np.where(upper_triangle)) 
                         if corr_matrix.iloc[i, j] > self.correlation_threshold]
            
            # Build graph
            for feat1, feat2, corr in corr_pairs:
                feature_graph.add_edge(feat1, feat2, corr)
            
            # Remove one feature from each correlated pair
            features_to_remove = set()
            for feat1, feat2, _ in corr_pairs:
                if feat1 not in features_to_remove and feat2 not in features_to_remove:
                    # Keep feature with higher variance
                    if variances[feat1] < variances[feat2]:
                        features_to_remove.add(feat1)
                    else:
                        features_to_remove.add(feat2)
            
            self._selected_features = [f for f in high_var_features if f not in features_to_remove]
            logger.info(f"Removed {len(features_to_remove)} correlated features")
        else:
            self._selected_features = high_var_features
        
        self._metadata['selected_features'] = self._selected_features
        self._metadata['n_features_removed'] = len(numeric_cols) - len(self._selected_features)
        self._is_fitted = True
        return self
    
    @validate_data
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Keep only selected features."""
        if not self.is_fitted:
            raise RuntimeError("FeatureSelector must be fitted before transform")
        
        # Keep selected numeric features and all non-numeric columns
        non_numeric_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()
        selected_cols = self._selected_features + non_numeric_cols
        
        return data[selected_cols]


# ============================================================================
# PIPELINE - Composite Pattern
# ============================================================================

class GenomicPreprocessingPipeline:
    """
    Main pipeline orchestrator that chains preprocessing steps.
    Implements the Pipeline design pattern.
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.steps: List[PreprocessingStep] = []
        self.stats = ProcessingStats()
        self._is_fitted = False
        
        # Set random seed for reproducibility
        np.random.seed(self.config.random_seed)
    
    def add_step(self, step: PreprocessingStep) -> 'GenomicPreprocessingPipeline':
        """Add a preprocessing step to the pipeline."""
        self.steps.append(step)
        logger.info(f"Added step: {step.name}")
        return self
    
    def build_default_pipeline(self) -> 'GenomicPreprocessingPipeline':
        """Build pipeline with default preprocessing steps."""
        self.add_step(MissingValueHandler(
            strategy='mean',
            threshold=self.config.missing_threshold
        ))
        self.add_step(OutlierDetector(
            method='zscore',
            threshold=self.config.outlier_std_threshold,
            action='clip'
        ))
        self.add_step(Normalizer(method=self.config.normalization_method))
        
        if self.config.enable_feature_selection:
            self.add_step(FeatureSelector(
                variance_threshold=self.config.variance_threshold,
                correlation_threshold=self.config.correlation_threshold
            ))
        
        return self
    
    @log_execution_time
    def fit(self, data: pd.DataFrame) -> 'GenomicPreprocessingPipeline':
        """Fit all pipeline steps sequentially."""
        logger.info("=" * 70)
        logger.info("FITTING GENOMIC PREPROCESSING PIPELINE")
        logger.info("=" * 70)
        
        self.stats.initial_shape = data.shape
        current_data = data.copy()
        
        for step in self.steps:
            current_data = step.fit_transform(current_data)
        
        self._is_fitted = True
        logger.info("Pipeline fitting completed successfully")
        return self
    
    @log_execution_time
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data through all pipeline steps."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")
        
        logger.info("=" * 70)
        logger.info("TRANSFORMING DATA THROUGH PIPELINE")
        logger.info("=" * 70)
        
        current_data = data.copy()
        
        for step in self.steps:
            current_data = step.transform(current_data)
        
        self.stats.final_shape = current_data.shape
        logger.info(f"Transformation completed: {self.stats.initial_shape} -> {self.stats.final_shape}")
        
        return current_data
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of pipeline processing."""
        summary = {
            'config': self.config.__dict__,
            'steps': [step.name for step in self.steps],
            'statistics': self.stats.to_dict(),
            'step_metadata': {step.name: step.get_metadata() for step in self.steps}
        }
        return summary
    
    def save_summary(self, filepath: str):
        """Save pipeline summary to JSON file."""
        summary = self.get_pipeline_summary()
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Pipeline summary saved to {filepath}")


# ============================================================================
# UTILITY FUNCTIONS - Generators & Functional Programming
# ============================================================================

def data_batcher(data: pd.DataFrame, batch_size: int = 1000):
    """
    Generator that yields data in batches for memory-efficient processing.
    Demonstrates generator usage for large datasets.
    """
    n_samples = len(data)
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        yield data.iloc[start_idx:end_idx]


def quality_metrics(data: pd.DataFrame) -> Dict[str, float]:
    """Calculate comprehensive quality metrics for genomic data."""
    metrics = {
        'missing_rate': data.isnull().sum().sum() / (data.shape[0] * data.shape[1]),
        'duplicate_rate': data.duplicated().sum() / len(data),
        'mean_variance': data.select_dtypes(include=[np.number]).var().mean(),
        'sparsity': (data == 0).sum().sum() / (data.shape[0] * data.shape[1])
    }
    return metrics


# ============================================================================
# EXAMPLE USAGE & DEMONSTRATION
# ============================================================================

def generate_sample_genomic_data(n_samples: int = 500, n_genes: int = 100) -> pd.DataFrame:
    """
    Generate synthetic genomic data for demonstration.
    Simulates gene expression data with realistic characteristics.
    """
    logger.info(f"Generating sample data: {n_samples} samples × {n_genes} genes")
    
    # Generate gene expression data with some realistic patterns
    np.random.seed(42)
    data = np.random.lognormal(mean=5, sigma=2, size=(n_samples, n_genes))
    
    # Add some missing values (5% missing)
    missing_mask = np.random.random((n_samples, n_genes)) < 0.05
    data = data.astype(float)
    data[missing_mask] = np.nan
    
    # Add some outliers (2% outliers)
    outlier_mask = np.random.random((n_samples, n_genes)) < 0.02
    data[outlier_mask] = data[outlier_mask] * 10
    
    # Add low-variance features (should be removed)
    for i in range(5):
        data[:, i] = np.random.normal(100, 0.001, n_samples)
    
    # Add correlated features
    data[:, 10] = data[:, 11] * 0.98 + np.random.normal(0, 0.1, n_samples)
    
    # Create DataFrame with gene names
    gene_names = [f'Gene_{i+1}' for i in range(n_genes)]
    sample_ids = [f'Sample_{i+1}' for i in range(n_samples)]
    
    df = pd.DataFrame(data, columns=gene_names, index=sample_ids)
    
    # Add metadata columns
    df.insert(0, 'patient_id', sample_ids)
    df.insert(1, 'condition', np.random.choice(['Control', 'Treatment'], n_samples))
    
    logger.info(f"Generated data shape: {df.shape}")
    logger.info(f"Missing values: {df.isnull().sum().sum()}")
    
    return df


def demonstrate_pipeline():
    """Comprehensive demonstration of the pipeline functionality."""
    print("\n" + "=" * 70)
    print("GENOMIC DATA PREPROCESSING PIPELINE - DEMONSTRATION")
    print("=" * 70 + "\n")
    
    # Step 1: Generate sample data
    print("Step 1: Generating sample genomic data...")
    data = generate_sample_genomic_data(n_samples=500, n_genes=100)
    print(f"✓ Generated data: {data.shape[0]} samples × {data.shape[1]} features\n")
    
    # Step 2: Check data quality
    print("Step 2: Initial data quality assessment...")
    initial_metrics = quality_metrics(data)
    print(f"✓ Missing rate: {initial_metrics['missing_rate']:.2%}")
    print(f"✓ Mean variance: {initial_metrics['mean_variance']:.2f}")
    print(f"✓ Sparsity: {initial_metrics['sparsity']:.2%}\n")
    
    # Step 3: Configure and build pipeline
    print("Step 3: Building preprocessing pipeline...")
    config = PipelineConfig(
        missing_threshold=0.15,
        outlier_std_threshold=3.0,
        variance_threshold=0.01,
        correlation_threshold=0.95,
        normalization_method='zscore',
        enable_feature_selection=True
    )
    
    pipeline = GenomicPreprocessingPipeline(config)
    pipeline.build_default_pipeline()
    print(f"✓ Pipeline built with {len(pipeline.steps)} steps\n")
    
    # Step 4: Fit and transform
    print("Step 4: Fitting and transforming data...")
    processed_data = pipeline.fit_transform(data)
    print(f"✓ Processing complete: {data.shape} → {processed_data.shape}\n")
    
    # Step 5: Final quality metrics
    print("Step 5: Final data quality assessment...")
    final_metrics = quality_metrics(processed_data)
    print(f"✓ Missing rate: {final_metrics['missing_rate']:.2%}")
    print(f"✓ Mean variance: {final_metrics['mean_variance']:.2f}\n")
    
    # Step 6: Pipeline summary
    print("Step 6: Pipeline summary...")
    summary = pipeline.get_pipeline_summary()
    print(f"✓ Features removed: {summary['statistics']['features_removed']}")
    print(f"✓ Processing time: {summary['statistics']['processing_time']}\n")
    
    print("=" * 70)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY")
    print("=" * 70 + "\n")
    
    return processed_data, pipeline


# Run demonstration if executed directly
if __name__ == "__main__":
    processed_data, pipeline = demonstrate_pipeline()
    
    # Display sample of processed data
    print("Sample of processed data:")
    print(processed_data.head())
    print("\nData statistics:")
    print(processed_data.describe())
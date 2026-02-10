# Genomic Data Preprocessing Pipeline

A production-ready Python pipeline for preprocessing genomic datasets using advanced programming concepts including OOP, functional programming, and efficient data structures.

## 🎯 Project Overview

This project implements a comprehensive data preprocessing pipeline for genomic data analysis, demonstrating:
- Object-Oriented Programming (Abstract Base Classes, Inheritance)
- Functional Programming (Decorators, Generators)
- Custom Data Structures (Sparse Matrices, Graphs)
- Scientific Computing (NumPy, Pandas)
- Real-world Data Processing (NCBI GEO datasets)

## 🏗️ Architecture
```
genomic_preprocessing_pipeline/
├── src/
│   ├── pipeline.py              # Main pipeline implementation
│   └── __init__.py
├── scripts/
│   ├── download_geo_data.py     # GEO data downloader
│   ├── process_geo_data.py      # Full data processor
│   └── process_geo_simple.py    # Memory-efficient processor
├── notebooks/
│   └── *.ipynb                  # Jupyter notebooks for analysis
├── data/
│   ├── raw/                     # Raw downloaded data
│   └── processed/               # Processed output data
├── results/                     # Pipeline reports and summaries
└── requirements.txt             # Python dependencies
```

## 🚀 Features

### Pipeline Components
1. **Missing Value Handler**: Mean/median/zero imputation strategies
2. **Outlier Detector**: Z-score and IQR methods with clipping
3. **Normalizer**: Z-score, Min-Max, and Robust scaling
4. **Feature Selector**: Variance and correlation-based selection

### Advanced Programming Concepts
- **Decorators**: `@log_execution_time`, `@validate_data`, `@cache_result`
- **Abstract Base Classes**: Modular preprocessing step interface
- **Design Patterns**: Strategy, Pipeline, Factory patterns
- **Custom Data Structures**: Sparse matrix, Feature graph with DFS
- **Memory Management**: Batch processing with generators

## 📦 Installation

## 📁 Data Files

**Note:** Raw and processed data files are not included in this repository due to size constraints.

To use this pipeline:
1. Download data using `scripts/download_geo_data.py`
2. Or use your own genomic CSV files in `data/raw/`
3. Processed outputs will be saved to `data/processed/`

Sample data can be generated using:
```python
from pipeline import generate_sample_genomic_data
data = generate_sample_genomic_data(n_samples=500, n_genes=100)
```

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/RohanDevre36/genomic-preprocessing-pipeline.git
cd genomic-preprocessing-pipeline
```

2. **Create virtual environment:**
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🎓 Usage

### Download Genomic Data
```bash
cd scripts
python download_geo_data.py
```

Choose from recommended datasets:
- GSE48558: Breast Cancer (Easy, ~22k genes)
- GSE152075: COVID-19 (Medium, ~20k genes)
- GSE50760: Lung Cancer (Easy, ~20k genes)

### Process Data

**Standard processing:**
```bash
python process_geo_data.py GSE48558
```

**Memory-efficient (for large datasets):**
```bash
python process_geo_simple.py GSE48558
```

### Python API
```python
from pipeline import GenomicPreprocessingPipeline, PipelineConfig

# Configure pipeline
config = PipelineConfig(
    missing_threshold=0.15,
    outlier_std_threshold=3.0,
    normalization_method='zscore',
    enable_feature_selection=True
)

# Build and run pipeline
pipeline = GenomicPreprocessingPipeline(config)
pipeline.build_default_pipeline()

processed_data = pipeline.fit_transform(data)
```

## 📊 Example Results

**Dataset:** GSE48558 (Breast Cancer Gene Expression)
- **Input:** 170 samples × 32,321 genes
- **Output:** 170 samples × normalized data
- **Processing:** Missing value handling, outlier detection, Z-score normalization

## 🧪 Project Structure Details

### `src/pipeline.py`
Core pipeline implementation with:
- Abstract base class `PreprocessingStep`
- Concrete implementations: `MissingValueHandler`, `OutlierDetector`, `Normalizer`, `FeatureSelector`
- Main orchestrator: `GenomicPreprocessingPipeline`
- Custom data structures: `SparseMatrix`, `FeatureGraph`

### `scripts/`
- **download_geo_data.py**: Interactive downloader for GEO datasets
- **process_geo_data.py**: Complete processing with feature selection
- **process_geo_simple.py**: Memory-efficient version without correlation analysis

### `notebooks/`
Jupyter notebooks for exploration and visualization

## 🔬 Industry Applications

- **Biotechnology**: Drug discovery, target identification
- **Pharmaceuticals**: Clinical trial analysis, biomarker detection
- **Healthcare Research**: Disease diagnosis, precision medicine
- **Academic Research**: Genomic studies, cancer research

## 📚 Technologies Used

- **Python 3.x**
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **SciPy**: Scientific computing
- **Matplotlib/Seaborn**: Visualization
- **GEOparse**: GEO data access

## 🎯 Learning Objectives Demonstrated

✅ Advanced Python programming (OOP, functional programming)  
✅ Efficient data structures and algorithms  
✅ Scientific computing with NumPy/Pandas  
✅ Clean code and documentation practices  
✅ Real-world genomic data handling  

## 📝 License

MIT License - Feel free to use for educational purposes

## 👤 Author

**Rohan Devre**  
Advanced Programming (Python/R) & Data Structures Module  
Northeastern University

## 🙏 Acknowledgments

- Data source: NCBI Gene Expression Omnibus (GEO)
- Course: Advanced Programming Module
- Dataset: GSE48558 and other public genomic datasets
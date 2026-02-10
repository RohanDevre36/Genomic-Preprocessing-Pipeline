"""
Download Real Genomic Data from NCBI Gene Expression Omnibus (GEO)
===================================================================
This script downloads real gene expression data from published research studies.

Usage:
    python download_geo_data.py

Author: Genomic Pipeline Project
"""

import os
import sys

# Check if GEOparse is installed
try:
    import GEOparse
except ImportError:
    print("ERROR: GEOparse not installed!")
    print("Please run: pip install GEOparse")
    sys.exit(1)

import pandas as pd
import numpy as np

# Create data directories if they don't exist
os.makedirs('../data/raw', exist_ok=True)
os.makedirs('../data/processed', exist_ok=True)

print("=" * 70)
print("GEO GENOMIC DATA DOWNLOADER")
print("=" * 70)

# ============================================================================
# CURATED DATASETS - RECOMMENDED FOR THIS PROJECT
# ============================================================================

RECOMMENDED_DATASETS = {
    '1': {
        'id': 'GSE48558',
        'title': 'Breast Cancer Gene Expression',
        'samples': 133,
        'genes': '~22,000',
        'description': 'Small, clean dataset - PERFECT FOR BEGINNERS',
        'difficulty': 'Easy',
        'size_mb': '~50 MB'
    },
    '2': {
        'id': 'GSE152075',
        'title': 'COVID-19 Patient Blood Samples',
        'samples': 430,
        'genes': '~20,000',
        'description': 'Medium-sized COVID research data',
        'difficulty': 'Medium',
        'size_mb': '~120 MB'
    },
    '3': {
        'id': 'GSE68849',
        'title': 'Whole Blood Gene Expression',
        'samples': 670,
        'genes': '~25,000',
        'description': 'Large clinical dataset',
        'difficulty': 'Advanced',
        'size_mb': '~200 MB'
    },
    '4': {
        'id': 'GSE50760',
        'title': 'Lung Cancer RNA-Seq',
        'samples': 86,
        'genes': '~20,000',
        'description': 'Small cancer genomics dataset',
        'difficulty': 'Easy',
        'size_mb': '~40 MB'
    }
}

# ============================================================================
# DOWNLOAD FUNCTION
# ============================================================================

def download_geo_dataset(geo_id, max_samples=None, save_raw=True):
    """
    Download and process GEO dataset.
    
    Parameters:
    -----------
    geo_id : str
        GEO accession ID (e.g., 'GSE48558')
    max_samples : int or None
        Maximum number of samples to include (None = all samples)
    save_raw : bool
        Whether to save the raw downloaded data
    
    Returns:
    --------
    pandas.DataFrame or None
        Processed gene expression data
    """
    
    print(f"\n{'=' * 70}")
    print(f"DOWNLOADING DATASET: {geo_id}")
    print(f"{'=' * 70}")
    print("\n⏳ This may take 2-5 minutes depending on dataset size...")
    print("   Please be patient...\n")
    
    try:
        # Download dataset from GEO
        print(f"📥 Step 1/4: Downloading {geo_id} from NCBI GEO...")
        gse = GEOparse.get_GEO(geo=geo_id, destdir="../data/raw/")
        
        print(f"✓ Download successful!\n")
        
        # Display metadata
        print(f"📊 Dataset Information:")
        print(f"  • Title: {gse.metadata.get('title', ['Unknown'])[0]}")
        print(f"  • Organism: {gse.metadata.get('sample_organism', ['Unknown'])[0] if 'sample_organism' in gse.metadata else 'Unknown'}")
        print(f"  • Total samples: {len(gse.gsms)}")
        print(f"  • Submission date: {gse.metadata.get('submission_date', ['Unknown'])[0]}")
        
        # Get platform info
        if 'platform_id' in gse.metadata:
            print(f"  • Platform: {gse.metadata['platform_id'][0]}")
        
        # Convert to DataFrame
        print(f"\n🔄 Step 2/4: Converting to DataFrame...")
        
        # Try different column names for expression values
        value_columns = ['VALUE', 'value', 'RPKM', 'TPM', 'FPKM', 'COUNT']
        
        data = None
        column_used = None
        
        for col in value_columns:
            try:
                data = gse.pivot_samples(col)
                column_used = col
                print(f"✓ Successfully extracted expression values using column: '{col}'")
                break
            except KeyError:
                continue
            except Exception as e:
                continue
        
        if data is None:
            print("⚠ Warning: Standard column names not found, trying generic approach...")
            try:
                # Try to get any numeric data
                data = gse.pivot_samples('VALUE')
                column_used = 'VALUE'
            except Exception as e:
                print(f"❌ Error: Could not extract expression data")
                print(f"   Details: {str(e)}")
                return None
        
        # Transpose so samples are rows (standard ML format)
        print(f"\n🔄 Step 3/4: Formatting data...")
        data = data.T
        
        # Handle sample limiting
        original_samples = len(data)
        if max_samples and len(data) > max_samples:
            print(f"⚠ Dataset has {len(data)} samples, limiting to {max_samples}")
            data = data.iloc[:max_samples, :]
        
        # Clean data
        print(f"🧹 Step 4/4: Cleaning data...")
        
        # Remove columns with all NaN
        data = data.dropna(axis=1, how='all')
        
        # Convert to numeric, handling any string values
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Get final statistics
        print(f"\n✓ Data processing complete!")
        print(f"\n📊 Final Dataset Statistics:")
        print(f"  • Shape: {data.shape[0]} samples × {data.shape[1]} genes")
        print(f"  • Missing values: {data.isnull().sum().sum():,} ({(data.isnull().sum().sum() / data.size * 100):.2f}%)")
        print(f"  • Expression range: [{data.min().min():.2f}, {data.max().max():.2f}]")
        print(f"  • Mean expression: {data.mean().mean():.2f}")
        print(f"  • Median expression: {data.median().median():.2f}")
        
        # Save raw data
        if save_raw:
            output_file = f"../data/raw/{geo_id}_raw.csv"
            print(f"\n💾 Saving raw data to: {output_file}")
            data.to_csv(output_file)
            print(f"✓ Saved successfully!")
            
            # Also save metadata as JSON
            import json
            metadata_file = f"../data/raw/{geo_id}_metadata.json"
            metadata = {
                'geo_id': geo_id,
                'title': gse.metadata.get('title', ['Unknown'])[0],
                'samples': len(data),
                'genes': data.shape[1],
                'value_column': column_used,
                'download_date': pd.Timestamp.now().isoformat(),
                'original_samples': original_samples
            }
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✓ Metadata saved to: {metadata_file}")
        
        # Show data preview
        print(f"\n📋 Data Preview (first 5 samples, first 5 genes):")
        print(data.iloc[:5, :5])
        
        return data
        
    except Exception as e:
        print(f"\n❌ ERROR: Failed to download {geo_id}")
        print(f"   Error type: {type(e).__name__}")
        print(f"   Error message: {str(e)}")
        print(f"\n🔧 Troubleshooting:")
        print(f"   1. Check your internet connection")
        print(f"   2. Verify the GEO ID is correct: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={geo_id}")
        print(f"   3. Try a different dataset from the recommended list")
        print(f"   4. The dataset might be temporarily unavailable")
        return None

# ============================================================================
# INTERACTIVE MENU
# ============================================================================

def show_menu():
    """Display interactive menu for dataset selection."""
    
    print("\n" + "=" * 70)
    print("RECOMMENDED DATASETS FOR YOUR PROJECT")
    print("=" * 70)
    
    for key, dataset in RECOMMENDED_DATASETS.items():
        print(f"\n[{key}] {dataset['title']}")
        print(f"    ID: {dataset['id']}")
        print(f"    Samples: {dataset['samples']} | Genes: {dataset['genes']}")
        print(f"    Difficulty: {dataset['difficulty']} | Size: {dataset['size_mb']}")
        print(f"    📝 {dataset['description']}")
    
    print(f"\n[5] Enter custom GEO ID")
    print(f"[0] Exit")
    print("=" * 70)

def interactive_download():
    """Interactive dataset download interface."""
    
    while True:
        show_menu()
        
        choice = input("\nSelect dataset to download (0-5): ").strip()
        
        if choice == '0':
            print("\n👋 Exiting. Goodbye!")
            break
        
        elif choice in ['1', '2', '3', '4']:
            dataset = RECOMMENDED_DATASETS[choice]
            geo_id = dataset['id']
            
            print(f"\n✓ You selected: {dataset['title']}")
            
            # Ask about sample limiting
            if dataset['samples'] > 200:
                limit = input(f"\n   Limit to 200 samples for faster processing? (y/n, default=y): ").strip().lower()
                max_samples = 200 if limit != 'n' else None
            else:
                max_samples = None
            
            # Download
            data = download_geo_dataset(geo_id, max_samples=max_samples)
            
            if data is not None:
                print("\n" + "=" * 70)
                print("✓ SUCCESS! NEXT STEPS:")
                print("=" * 70)
                print(f"""
Your data is ready! To use it in your pipeline:

1. In your Python script or notebook:

   import pandas as pd
   from pipeline import GenomicPreprocessingPipeline, PipelineConfig
   
   # Load the data
   data = pd.read_csv('../data/raw/{geo_id}_raw.csv', index_col=0)
   
   # Process with pipeline
   config = PipelineConfig()
   pipeline = GenomicPreprocessingPipeline(config)
   pipeline.build_default_pipeline()
   
   processed = pipeline.fit_transform(data)
   processed.to_csv('../data/processed/{geo_id}_processed.csv')

2. Or run the complete example:
   python scripts/process_geo_data.py {geo_id}
                """)
            
            another = input("\nDownload another dataset? (y/n): ").strip().lower()
            if another != 'y':
                break
        
        elif choice == '5':
            custom_id = input("\nEnter GEO accession ID (e.g., GSE12345): ").strip().upper()
            
            if not custom_id.startswith('GSE'):
                print("⚠ Warning: GEO IDs usually start with 'GSE'")
            
            confirm = input(f"Download {custom_id}? (y/n): ").strip().lower()
            if confirm == 'y':
                data = download_geo_dataset(custom_id, max_samples=200)
                
                if data is not None:
                    print(f"\n✓ Successfully downloaded {custom_id}")
            
            another = input("\nDownload another dataset? (y/n): ").strip().lower()
            if another != 'y':
                break
        
        else:
            print("❌ Invalid choice. Please select 0-5.")

# ============================================================================
# QUICK DOWNLOAD FUNCTION (for command line use)
# ============================================================================

def quick_download(geo_id='GSE48558'):
    """Quick download of recommended dataset."""
    print("QUICK DOWNLOAD MODE")
    print(f"Downloading recommended dataset: {geo_id}")
    return download_geo_dataset(geo_id, max_samples=200)

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    
    print("""
╔════════════════════════════════════════════════════════════════════╗
║                                                                    ║
║         GEO GENOMIC DATA DOWNLOADER                                ║
║         Real Research Data for Your Pipeline Project               ║
║                                                                    ║
╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        # Command line mode
        geo_id = sys.argv[1].upper()
        print(f"Command line mode: Downloading {geo_id}")
        data = download_geo_dataset(geo_id, max_samples=200)
    else:
        # Interactive mode
        interactive_download()
    
    print("\n" + "=" * 70)
    print("Thank you for using GEO Data Downloader!")
    print("=" * 70)
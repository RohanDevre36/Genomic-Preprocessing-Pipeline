"""
Process Downloaded GEO Data with Pipeline (Memory-Efficient Version)
====================================================================
This version skips correlation-based feature selection to avoid memory issues.
"""

import sys
import os

# Get the absolute path to the src directory
script_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(script_dir), 'src')
sys.path.insert(0, src_dir)

import pandas as pd
from pipeline import (
    GenomicPreprocessingPipeline,
    PipelineConfig,
    quality_metrics,
    MissingValueHandler,
    OutlierDetector,
    Normalizer
)

def process_geo_data_simple(geo_id):
    """Process GEO data without memory-intensive feature selection."""
    
    print("=" * 70)
    print(f"PROCESSING GEO DATASET: {geo_id} (Memory-Efficient Mode)")
    print("=" * 70)
    
    # Build absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    input_file = os.path.join(project_root, 'data', 'raw', f'{geo_id}_raw.csv')
    
    print(f"\n📂 Loading data from: {input_file}")
    
    try:
        data = pd.read_csv(input_file, index_col=0)
        print(f"✓ Loaded data: {data.shape}")
    except FileNotFoundError:
        print(f"❌ Error: File not found!")
        print(f"   Please download the data first using: python download_geo_data.py")
        return
    
    # Check quality before processing
    print("\n📊 Data Quality Before Processing:")
    initial_metrics = quality_metrics(data)
    for metric, value in initial_metrics.items():
        print(f"  • {metric}: {value:.4f}")
    
    # Configure pipeline WITHOUT feature selection
    print("\n⚙️ Configuring memory-efficient pipeline...")
    print("   (Skipping correlation-based feature selection)")
    
    pipeline = GenomicPreprocessingPipeline()
    
    # Add only memory-efficient steps
    pipeline.add_step(MissingValueHandler(strategy='mean', threshold=0.15))
    pipeline.add_step(OutlierDetector(method='zscore', threshold=3.0, action='clip'))
    pipeline.add_step(Normalizer(method='zscore'))
    
    print(f"✓ Pipeline built with {len(pipeline.steps)} steps (no feature selection)")
    
    # Process data
    print("\n🔄 Processing data through pipeline...")
    processed = pipeline.fit_transform(data)
    
    print(f"\n✓ Processing complete!")
    print(f"  Input shape: {data.shape}")
    print(f"  Output shape: {processed.shape}")
    
    # Check quality after processing
    print("\n📊 Data Quality After Processing:")
    final_metrics = quality_metrics(processed)
    for metric, value in final_metrics.items():
        print(f"  • {metric}: {value:.4f}")
    
    # Save results
    output_file = os.path.join(project_root, 'data', 'processed', f'{geo_id}_processed.csv')
    processed.to_csv(output_file)
    print(f"\n💾 Saved processed data to: {output_file}")
    
    # Save pipeline summary
    summary_file = os.path.join(project_root, 'results', f'{geo_id}_pipeline_summary.json')
    pipeline.save_summary(summary_file)
    print(f"💾 Saved pipeline summary to: {summary_file}")
    
    print("\n" + "=" * 70)
    print("✓ PROCESSING COMPLETE!")
    print("=" * 70)
    
    return processed

if __name__ == "__main__":
    if len(sys.argv) > 1:
        geo_id = sys.argv[1].upper()
    else:
        geo_id = input("Enter GEO ID (e.g., GSE48558): ").strip().upper()
    
    process_geo_data_simple(geo_id)
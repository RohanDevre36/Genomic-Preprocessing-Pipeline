import sys
sys.path.append('src')

from pipeline import generate_sample_genomic_data, GenomicPreprocessingPipeline, PipelineConfig

def test_pipeline():
    print("=" * 70)
    print("TESTING PIPELINE SETUP")
    print("=" * 70)
    
    # Generate sample data
    print("\n1. Generating sample data...")
    data = generate_sample_genomic_data(n_samples=200, n_genes=50)
    print(f"   ✓ Data generated: {data.shape}")
    
    # Create pipeline
    print("\n2. Building pipeline...")
    config = PipelineConfig()
    pipeline = GenomicPreprocessingPipeline(config)
    pipeline.build_default_pipeline()
    print(f"   ✓ Pipeline created with {len(pipeline.steps)} steps")
    
    # Process data
    print("\n3. Processing data...")
    processed = pipeline.fit_transform(data)
    print(f"   ✓ Processing complete: {data.shape} → {processed.shape}")
    
    print("\n" + "=" * 70)
    print("✓ ALL TESTS PASSED! Setup is successful!")
    print("=" * 70)
    
    return processed, pipeline

if __name__ == "__main__":
    test_pipeline()
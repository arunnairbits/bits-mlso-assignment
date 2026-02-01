from pyspark.mllib.random import RandomRDDs

def generate_synthetic_data(spark, num_rows=50000, num_features=10, partitions=2):
    """
    Generates a synthetic RDD with labeled data.
    Labels are generated based on a simple sum threshold logic.
    """
    print(f"Generating {num_rows} rows with {num_features} features...")
    sc = spark.sparkContext
    
    # Generate random vectors
    # Note: We create data with default partitions first
    data = RandomRDDs.uniformVectorRDD(sc, num_rows, num_features).map(lambda v: v.tolist())
    
    # Add a synthetic label (last column)
    # If sum of vector > half of num_features, label is 1.0, else 0.0
    threshold = num_features / 2.0
    labeled_data = data.map(lambda row: row + [1.0 if sum(row) > threshold else 0.0])
    
    return labeled_data
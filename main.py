from pyspark.sql import SparkSession
import numpy as np
from src.data_loader import generate_synthetic_data
from src.model import LogisticRegressionTrainer

def main():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("Assignment2_Logistic_Optimization") \
        .master("local[*]") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # 1. Load Data
        raw_data = generate_synthetic_data(spark, num_rows=50000, num_features=10)
        
        # 2. Initialize Trainer
        trainer = LogisticRegressionTrainer(spark, iterations=20, learning_rate=0.1)
        
        # 3. Run Naive Implementation
        t_naive, w_naive = trainer.train(raw_data, mode="naive")
        
        # 4. Run Optimized Implementation
        t_opt, w_opt = trainer.train(raw_data, mode="optimized")
        
        # 5. Results & Validation
        print("\n" + "="*50)
        print(" [P3] RESULTS AND PERFORMANCE METRICS")
        print("="*50)
        print(f"Naive Implementation Time:     {t_naive:.4f} seconds")
        print(f"Optimized Implementation Time: {t_opt:.4f} seconds")
        print(f"Speedup Factor:                {t_naive / t_opt:.2f}x")
        print("-" * 50)
        
        # Correctness Check
        weight_diff = np.linalg.norm(w_naive - w_opt)
        print(f"Euclidean Distance between weights: {weight_diff:.6f}")
        if weight_diff < 1e-5:
            print("Validation: PASS (Optimizations maintained mathematical correctness)")
        else:
            print("Validation: FAIL (Results diverged)")
        print("="*50)

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
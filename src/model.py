import time
import numpy as np
from src.utils import compute_gradient

class LogisticRegressionTrainer:
    def __init__(self, spark, learning_rate=0.1, iterations=10):
        self.spark = spark
        self.sc = spark.sparkContext
        self.lr = learning_rate
        self.iterations = iterations

    def train(self, data_rdd, mode="naive"):
        """
        Orchestrates the training process based on the selected mode.
        """
        # Initialize weights
        num_features = len(data_rdd.first()) - 1
        w = np.zeros(num_features)
        
        print(f"\n--- Starting Training [Mode: {mode.upper()}] ---")
        
        # [System Optimization 1] Repartitioning (Task Distribution)
        # Webinar 2: Align partitions with cores to avoid skew.
        if mode == "optimized":
            # Hardcoded to 4 for demo, in prod use sc.defaultParallelism
            data_rdd = data_rdd.repartition(4) 
        
        # [System Optimization 2] Caching
        # Webinar 2: Critical for iterative algorithms.
        if mode == "optimized":
            data_rdd.cache()
            # Trigger lazy evaluation to measure load time separately
            data_rdd.count() 
            print("System Optimization: Data cached in RAM.")

        start_time = time.time()
        
        for i in range(self.iterations):
            # [System Optimization 3] Broadcasting
            # Efficiently send weights to all workers
            if mode == "optimized":
                w_bc = self.sc.broadcast(w)
                current_w = w_bc.value
            else:
                current_w = w
                
            # Map Phase: Compute Gradient at each point
            # Reduce Phase: Sum gradients from all workers
            gradient_sum = data_rdd.map(lambda p: compute_gradient(p, current_w)) \
                                   .reduce(lambda x, y: x + y)
            
            # Driver Step (Serial Update)
            # In optimized mode, count() is instant due to metadata/caching
            N = data_rdd.count() 
            avg_gradient = gradient_sum / N
            w -= self.lr * avg_gradient
            
        end_time = time.time()
        
        # Cleanup Resources
        if mode == "optimized":
            data_rdd.unpersist()
            
        return end_time - start_time, w
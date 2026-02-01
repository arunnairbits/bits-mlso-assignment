import numpy as np

def sigmoid(z):
    """
    Computes the sigmoid of z.
    Overflow stable implementation.
    """
    # Clip z to avoid overflow in exp
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def compute_gradient(point, current_w):
    """
    Mapper function to compute gradient for a single data point.
    Gradient = (h(x) - y) * x
    """
    features = np.array(point[:-1])
    label = point[-1]
    
    # Dot product
    z = np.dot(features, current_w)
    prediction = sigmoid(z)
    
    error = prediction - label
    gradient = error * features
    return gradient
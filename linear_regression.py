#!/usr/bin/env python3
"""Linear regression with gradient descent + closed-form."""
import random, sys

class LinearRegression:
    def __init__(self): self.weights = None; self.bias = 0
    def fit_gd(self, X, y, lr=0.01, epochs=1000):
        n, d = len(X), len(X[0])
        self.weights = [0.0]*d; self.bias = 0
        for e in range(epochs):
            preds = [sum(X[i][j]*self.weights[j] for j in range(d))+self.bias for i in range(n)]
            errors = [preds[i]-y[i] for i in range(n)]
            for j in range(d):
                self.weights[j] -= lr*sum(errors[i]*X[i][j] for i in range(n))/n
            self.bias -= lr*sum(errors)/n
    def predict(self, X):
        return [sum(x[j]*self.weights[j] for j in range(len(self.weights)))+self.bias for x in X]
    def r_squared(self, X, y):
        preds = self.predict(X)
        ss_res = sum((y[i]-preds[i])**2 for i in range(len(y)))
        mean_y = sum(y)/len(y)
        ss_tot = sum((yi-mean_y)**2 for yi in y)
        return 1 - ss_res/ss_tot if ss_tot > 0 else 0

if __name__ == "__main__":
    random.seed(42)
    X = [[x] for x in range(50)]
    y = [3*x[0] + 7 + random.gauss(0, 2) for x in X]
    lr = LinearRegression(); lr.fit_gd(X, y, lr=0.001, epochs=2000)
    print(f"Weight: {lr.weights[0]:.3f} (true: 3.0)")
    print(f"Bias:   {lr.bias:.3f} (true: 7.0)")
    print(f"R²:     {lr.r_squared(X, y):.4f}")

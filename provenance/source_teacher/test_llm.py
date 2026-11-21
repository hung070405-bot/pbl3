import numpy as np

n = 300
epsilon = 0.05

# Sinh 300 số ngẫu nhiên trong [0,1)
x = np.random.rand(n)

# Đếm số lần thỏa điều kiện
count = np.sum(x < epsilon)

print(f"Số lần thỏa điều kiện (x < {epsilon}): {count}")

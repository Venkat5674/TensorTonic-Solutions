### Make Diagonal Matrix

Given a vector $v \in \mathbb{R}^N$, construct an $N \times N$ matrix $D$ where $D_{ij} = v_i$ for $i = j$ and $D_{ij} = 0$ for $i \neq j$, without using `np.diag`.


**Step 1: Convert the input list to a NumPy array**

Convert `v` into a NumPy array so you can easily read its length (`values.size`) and preserve its exact data type (`values.dtype`, such as integers vs. floats).


**Step 2: Initialize an $N \times N$ matrix of zeros**

Create a square matrix filled with zeros matching the input's length and data type using `np.zeros((n, n), dtype=values.dtype)`.


**Step 3: Map vector elements onto the main diagonal**

The main diagonal consists of coordinates $(0, 0), (1, 1), \dots, (N-1, N-1)$. Generate an index array `idx = np.arange(n)` and use NumPy advanced indexing (`matrix[idx, idx] = values`) to assign every element of `values` to its matching row and column index simultaneously without a loop.


**Step 4: Return the resulting matrix**

Return `matrix` as an `np.ndarray` of shape `(N, N)`.
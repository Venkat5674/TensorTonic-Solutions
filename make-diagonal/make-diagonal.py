import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    
    # step -1 convert the input array to NUMPY ARRAY for reading it's length and exact data type.
    values = np.asarray(v);
    n =  values.size
    # step - 2 Initialize an N * N matrix of Zeros 
    matrix = np.zeros((n,n), dtype = values.dtype)
    #Step -3 Map vector element onto the main diagonal
    index = np.arange(n)
    matrix[index, index] = values
    #step - 4 Return the resulting matrix.
    return matrix
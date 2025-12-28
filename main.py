import numpy as np
from scipy.linalg import lu

# Finding inverse matrix

def inverse_via_lu(A):
    n = A.shape[0]
    P, L, U = lu(A)
    
    inv_A = np.zeros((n, n))
    I = np.eye(n)
    
    for i in range(n):
        b = I[:, i]
        Pb = np.dot(P.T, b)
        y = np.linalg.solve(L, Pb)
        x = np.linalg.solve(U, y)
        inv_A[:, i] = x
        
    return inv_A

def inverse_iterative(A, max_iter=100, tol=1e-10):
    n = A.shape[0]
    I = np.eye(n)
    
    norm_1 = np.linalg.norm(A, 1)
    norm_inf = np.linalg.norm(A, np.inf)
    X = A.T / (norm_1 * norm_inf)
    
    for k in range(max_iter):
        X_prev = X.copy()
        X = X @ (2 * I - A @ X)
        
        if np.linalg.norm(X - X_prev) < tol:
            break
            
    return X

# Finding eigenvalues and eigenvectors

def power_method(A, max_iter=1000, tol=1e-6):
    n = A.shape[0]

    vec = np.random.rand(n)
    vec = vec / np.linalg.norm(vec)
    
    eigenvalue = 0
    
    for _ in range(max_iter):
        vec_new = A @ vec
        
        vec_new = vec_new / np.linalg.norm(vec_new)
        
        new_eigenvalue = vec_new.T @ A @ vec_new
        
        if abs(new_eigenvalue - eigenvalue) < tol:
            return new_eigenvalue, vec_new
            
        eigenvalue = new_eigenvalue
        vec = vec_new
        
    return eigenvalue, vec

def jacobi_eigenvalue_method(A, max_iter=100, tol=1e-9):
    curr_A = A.copy()
    n = curr_A.shape[0]

    V = np.eye(n)
    
    for _ in range(max_iter):
        off_diag_mask = np.ones((n, n), dtype=bool)
        np.fill_diagonal(off_diag_mask, 0)

        p, q = np.unravel_index(np.argmax(np.abs(curr_A) * off_diag_mask), (n, n))

        if abs(curr_A[p, q]) < tol:
            break

        if curr_A[p, p] == curr_A[q, q]:
            theta = np.pi / 4
        else:
            theta = 0.5 * np.arctan(2 * curr_A[p, q] / (curr_A[p, p] - curr_A[q, q]))
            
        c = np.cos(theta)
        s = np.sin(theta)

        J = np.eye(n)
        J[p, p] = c
        J[q, q] = c
        J[p, q] = -s
        J[q, p] = s

        curr_A = J.T @ curr_A @ J

        V = V @ J

    eigenvalues = np.diag(curr_A)
    return eigenvalues, V

# Start of tests

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    matrix = np.array([
        [4.0, 1.0, 1.0],
        [1.0, 3.0, 2.0],
        [1.0, 2.0, 3.0]
    ])

    print("Original matrix A:")
    print(matrix)
    print("-" * 50)

    inv_lu = inverse_via_lu(matrix)
    print(f"1. Inverse matrix (LU decomposition):\n{inv_lu}")

    inv_iter = inverse_iterative(matrix)
    print(f"\n2. Inverse matrix (Iterative method):\n{inv_iter}")

    check = matrix @ inv_iter
    print(f"\n   Check (A * A_inv):\n{check}")
    print("-" * 50)

    eig_val_power, eig_vec_power = power_method(matrix)
    print(f"3. Power method: {eig_val_power:.4f}")
    print(f"   Vector: {eig_vec_power}")

    eig_vals_jacobi, eig_vecs_jacobi = jacobi_eigenvalue_method(matrix)
    print(f"\n4. Jacobi method (All eigenvalues):\n{eig_vals_jacobi}")
    print(f"   Eigenvectors (columns of matrix V):\n{eig_vecs_jacobi}")

    print(f"\n   Reference (numpy.linalg.eig):\n{np.linalg.eig(matrix)[0]}")
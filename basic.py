import numpy as np

def admm_factorization(M, Omega, r, rho=1.0, tol=1e-5, max_iter=100):
    """
    Simple ADMM-Factorization for matrix completion.
    
    Parameters:
    M: Input matrix with known entries (unknown entries are 0)
    Omega: List of (i,j) indices of known entries
    r: Desired rank of the completed matrix
    rho: Penalty parameter (controls convergence speed)
    tol: Tolerance for stopping the algorithm
    max_iter: Maximum number of iterations
    """
    # Get matrix dimensions
    m, n = M.shape
    
    # Initialize variables
    U = np.random.rand(m, r) * 0.1  # Small random initialization
    V = np.random.rand(n, r) * 0.1
    X = np.zeros((m, n))            # Matrix to hold completed entries
    Lambda = np.zeros((m, n))       # Lagrange multiplier matrix
    
    print("\nStarting ADMM-Factorization...")
    
    for k in range(max_iter):
        # Step 1: Update X
        # Keep known entries from M, use U*V^T - Lambda/rho for unknown entries
        X = U @ V.T - (1/rho) * Lambda
        for i, j in Omega:
            X[i, j] = M[i, j]  # Preserve known entries
        
        # Step 2: Update U
        # Solve: (V^T V) U^T = V^T (X + Lambda/rho)^T
        A = V.T @ V
        B = V.T @ (X + (1/rho) * Lambda).T
        U = np.linalg.lstsq(A, B, rcond=None)[0].T  # m x r
        
        # Step 3: Update V
        # Solve: (U^T U) V^T = U^T (X + Lambda/rho)
        A = U.T @ U
        B = U.T @ (X + (1/rho) * Lambda)
        V = np.linalg.lstsq(A, B, rcond=None)[0].T  # n x r
        
        # Step 4: Update Lambda
        Lambda = Lambda + rho * (X - U @ V.T)
        
        # Compute residual ||X - U V^T||_F and error on known entries
        residual = np.linalg.norm(X - U @ V.T, 'fro')
        error = np.sqrt(sum((X[i, j] - M[i, j])**2 for i, j in Omega))
        
        # Print progress every 20 iterations
        if k % 20 == 0:
            print(f"Iteration {k}: Residual = {residual:.2e}, Error on known entries = {error:.2e}")
            print("Current X:")
            print(X.round(2))
        
        # Stop if residual is small
        if residual < tol:
            print(f"Converged at iteration {k}: Residual = {residual:.2e}, Error = {error:.2e}")
            break
    
    return X

# Create a small synthetic matrix
def create_test_matrix():
    # True low-rank matrix (3x3, rank=1)
    U_true = np.array([[1], [2], [3]])  # 3x1
    V_true = np.array([[1, 2, 3]])      # 1x3
    M_true = U_true @ V_true           # 3x3 matrix: [[1,2,3], [2,4,6], [3,6,9]]
    
    # Incomplete matrix with some entries known
    M = np.zeros((3, 3))
    Omega = [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)]  # Known entry positions
    for i, j in Omega:
        M[i, j] = M_true[i, j]
    
    return M, Omega, M_true

# Run the test
if __name__ == "__main__":
    # Generate test data
    M, Omega, M_true = create_test_matrix()
    
    # Print matrices
    print("True Matrix (what we want to recover):")
    print(M_true)
    print("\nIncomplete Matrix (0 means missing):")
    print(M)
    
    # Run ADMM-Factorization
    X_completed = admm_factorization(M, Omega, r=1, rho=0.5)
    
    # Print completed matrix
    print("\nCompleted Matrix:")
    print(X_completed.round(2))
    
    # Compute and print errors
    error_known = np.sqrt(sum((X_completed[i, j] - M_true[i, j])**2 for i, j in Omega))
    error_all = np.linalg.norm(X_completed - M_true, 'fro')
    print(f"\nError on Known Entries: {error_known:.2e}")
    print(f"Error on All Entries: {error_all:.2e}")
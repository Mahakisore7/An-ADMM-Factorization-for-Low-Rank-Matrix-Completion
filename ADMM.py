import numpy as np

def admm_factorization(M, Omega, r, rho=1.0, tol=1e-7, max_iter=500):
    """
    ADMM-Factorization algorithm for low-rank matrix completion.
    
    Parameters:
    M (np.ndarray): Input matrix with known entries
    Omega (list): List of (i,j) indices of known entries
    r (int): Desired rank of the completed matrix
    rho (float): Penalty parameter for ADMM
    tol (float): Tolerance for convergence
    max_iter (int): Maximum number of iterations
    """
    m, n = M.shape
    U = np.random.rand(m, r)
    V = np.random.rand(n, r)
    X = np.zeros((m, n))
    Lambda = np.zeros((m, n))
    
    for k in range(max_iter):
        # Update X
        X_omega_c = U @ V.T - (1/rho) * Lambda
        X = X_omega_c.copy()
        for i, j in Omega:
            X[i, j] = M[i, j]
        
        # Update U
        A = V.T @ V
        B = V.T @ (X + (1/rho) * Lambda).T
        U = np.linalg.solve(A.T, B.T).T
        
        # Update V
        A = U.T @ U
        B = U.T @ (X + (1/rho) * Lambda)
        V = np.linalg.solve(A.T, B.T).T
        
        # Update Lambda
        Lambda = Lambda + rho * (X - U @ V.T)
        
        # Check convergence
        residual = np.linalg.norm(X - U @ V.T, 'fro') / np.linalg.norm(X, 'fro')
        if residual < tol:
            break
    
    return U @ V.T

def lmafit(M, Omega, r, tol=1e-7, max_iter=500):
    """
    LMaFit algorithm for low-rank matrix completion.
    """
    m, n = M.shape
    U = np.random.rand(m, r)
    V = np.random.rand(n, r)
    
    for k in range(max_iter):
        # Fix V, solve for U
        A = np.zeros((len(Omega), r))
        b = np.zeros(len(Omega))
        for idx, (i, j) in enumerate(Omega):
            A[idx] = V[j]
            b[idx] = M[i, j]
        U = np.linalg.lstsq(A, b, rcond=None)[0]
        
        # Fix U, solve for V
        A = np.zeros((len(Omega), r))
        b = np.zeros(len(Omega))
        for idx, (i, j) in enumerate(Omega):
            A[idx] = U[i]
            b[idx] = M[i, j]
        V = np.linalg.lstsq(A, b, rcond=None)[0]
        
        # Check error
        X = U @ V.T
        error = 0
        for i, j in Omega:
            error += (X[i, j] - M[i, j])**2
        error = np.sqrt(error)
        if error < tol:
            break
    
    return X

def scaled_asd(M, Omega, r, tol=1e-7, max_iter=500):
    """
    ScaledASD algorithm for low-rank matrix completion.
    """
    m, n = M.shape
    U = np.random.rand(m, r)
    V = np.random.rand(n, r)
    
    for k in range(max_iter):
        # Compute gradient for U
        grad_U = np.zeros((m, r))
        for i, j in Omega:
            grad_U[i] += (U[i] @ V[j] - M[i, j]) * V[j]
        scale_U = np.linalg.norm(V, 'fro')**2
        grad_U /= scale_U if scale_U > 0 else 1
        U -= 0.1 * grad_U  # Simple step size
        
        # Compute gradient for V
        grad_V = np.zeros((n, r))
        for i, j in Omega:
            grad_V[j] += (U[i] @ V[j] - M[i, j]) * U[i]
        scale_V = np.linalg.norm(U, 'fro')**2
        grad_V /= scale_V if scale_V > 0 else 1
        V -= 0.1 * grad_V
        
        # Check error
        X = U @ V.T
        error = 0
        for i, j in Omega:
            error += (X[i, j] - M[i, j])**2
        error = np.sqrt(error)
        if error < tol:
            break
    
    return X
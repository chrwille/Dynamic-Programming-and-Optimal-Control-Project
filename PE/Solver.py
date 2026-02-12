"""Solver.py

Template to solve the stochastic shortest path problem.

Dynamic Programming and Optimal Control
Fall 2025
Programming Exercise

Contact: Antonio Terpin aterpin@ethz.ch

Authors: Marius Baumann, Antonio Terpin

--
ETH Zurich
Institute for Dynamic Systems and Control
--
"""

import numpy as np
from typing import Tuple
from Const import Const
from ComputeExpectedStageCosts import *
from ComputeTransitionProbabilities import *
from scipy.sparse import csr_matrix, eye, lil_matrix
from scipy.sparse.linalg import spsolve

def solution(C: Const) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the optimal cost and the optimal control policy. 
    
    You can solve the SSP by any method:
    - Value Iteration
    - Policy Iteration
    - Linear Programming
    - A combination of the above
    - Others?

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.ndarray: The optimal cost to go for the stochastic SSP, 
            of shape (C.K,), where C.K is the number of states.
        np.ndarray: The optimal control policy for the stochastic SSP, 
            of shape (C.K,), where each entry is in C.input_space.
    """

    J_opt = np.zeros(C.K)
    u_opt = np.zeros(C.K, dtype=int)

    P = compute_transition_probabilities(C)
    Q = compute_expected_stage_cost(C)

    # Sparsify P for higher efficiency
    P_sparse = [csr_matrix(P[:, :, l]) for l in range(C.L)]

    # Policy Iteration:

    # Initialize policy
    u_opt = np.zeros(C.K, dtype=int) # start with no flap everywhere (greedy)
    stable = False
    # Precompute identity matrix for policy evaluation
    I = eye(C.K, format= "csr")
    # Main loop
    while not stable:
        # Initialize old policy and cost for convergence check
        u_old = u_opt.copy()
        J_old = J_opt.copy()
        
        #Policy evaluation

        # Construct policy transition matrix P_policy and policy cost Q_policy
        P_policy = csr_matrix((C.K, C.K))
        for l in range(C.L):
            mask = (u_opt == l)
            if np.any(mask):
                P_policy += P_sparse[l].multiply(mask.reshape(-1, 1))

        P_policy = P_policy.tocsr()
        Q_policy = Q[np.arange(C.K), u_opt]

        # Solve linear system (I - P_policy) J_opt = Q_policy
        J_opt = spsolve(I - P_policy, Q_policy)
        
        # Policy update
        J_new = np.zeros((C.K, C.L))
        for l in range(C.L):
            J_new[:, l] = Q[:, l] + P_sparse[l].dot(J_opt)

        u_opt = np.argmin(J_new, axis=1)

        # Check for convergence
        if np.array_equal(u_old, u_opt) or np.allclose(J_opt, J_old, rtol=1e-4, atol=1e-7):
            stable = True
    
    # Convert action indices to actual control values
    u_opt = np.array([C.input_space[idx] for idx in u_opt], dtype=int)

    # Output optimal cost and policy
    return J_opt, u_opt
        
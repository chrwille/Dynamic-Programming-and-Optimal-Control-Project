"""ComputeExpectedStageCosts.py

Template to compute the expected stage cost.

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
from Const import Const
from utils import *

def compute_expected_stage_cost(C: Const) -> np.array:
    """Computes the expected stage cost for the given problem.

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: Expected stage cost Q of shape (K,L), where
            - K is the size of the state space;
            - L is the size of the input space; and
            - Q[i,l] corresponds to the expected stage cost incurred when using input l at state i.
    """
    Q = np.zeros((C.K, C.L))
    # For each state and action, compute the expected stage cost
    for i in range(C.K):
        for l in range(C.L):
                if l == 0:  # no flap
                    h = 0
                elif l == 1:    # weak flap
                    h = C.lam_weak
                else:   # strong flap
                    h = C.lam_strong
                
                Q[i, l] = h - 1
    # Return the expected stage cost matrix
    return Q
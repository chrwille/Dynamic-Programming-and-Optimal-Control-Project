"""ComputeTransitionProbabilities.py

Template to compute the transition probability matrix.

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
from itertools import product

from utils import *

def compute_transition_probabilities(C:Const) -> np.array:
    """Computes the transition probability matrix P.

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: Transition probability matrix of shape (K,K,L), where:
            - K is the size of the state space;
            - L is the size of the input space.
            - P[i,j,l] corresponds to the probability of transitioning
              from the state i to the state j when input l is applied.
    """
    P = np.zeros((C.K, C.K, C.L))
    # Create state space
    state_space = C.state_space
    
    # Create dictionary to map state to index
    state_to_index = {state: index for index, state in enumerate(state_space)}

    # Create input space
    input_space = C.input_space

    # Loop over all states and inputs to compute transition probabilities
    for i in range(C.K):
        # Extract current state variables
        curr_state = state_space[i]
        y_curr = curr_state[0]
        v_curr = curr_state[1]
        ds_curr = curr_state[2 : 2 + C.M]
        hs_curr = curr_state[2 + C.M : ]

        
        # Set intermediate distances and heights
        if is_passing(C, y_curr, ds_curr[0], hs_curr[0]):   # currently passing the closest obstacle
            ds_next = np.zeros(C.M, dtype=int)
            hs_next = np.zeros(C.M, dtype=int)

            ds_next[0] = ds_curr[1] - 1
            hs_next[0] = hs_curr[1]

            ds_next[1:C.M-1] = ds_curr[2:C.M]
            hs_next[1:C.M-1] = hs_curr[2:C.M]

            ds_next[C.M-1] = 0
            hs_next[C.M-1] = C.S_h[0]
        else:   # Not currently passing the closest obstacle
            ds_next = np.zeros(C.M, dtype=int)
            hs_next = np.zeros(C.M, dtype=int)
            ds_next[0] = ds_curr[0] - 1
            ds_next[1:C.M] = ds_curr[1:C.M]
            hs_next = np.array(hs_curr)

        # Available free distance
        s = C.X - 1 - sum(ds_next)

        for l in range(C.L):

            # Flap uncertainty
            if l == 2:  # Strong flap
                w_flap_list = range(-C.V_dev, C.V_dev+1)
                p_flap = 1 / (2 * C.V_dev+1)
            else:   # No or weak flap
                w_flap_list = [0]
                p_flap = 1

            #Spawn uncertainty
            if s <= C.D_min-1:
                p_spawn = 0
            elif C.D_min <= s <= C.X - 1:
                p_spawn = spawn_probability(C, s)
            else:
                p_spawn = 1

            # Gap uncertainty
            p_gap = 1 / len(C.S_h)

            # Compute transition probabilities for all combinations of flap, spawn, and gap uncertainties
            for w_flap in w_flap_list:
                # implement dynamics
                v_next = min(max(v_curr + input_space[l] + w_flap - C.g, -C.V_max), C.V_max)
                y_next = min(max(y_curr + v_curr, 0), C.Y - 1)
                # Compute transition probabilities for all combinations of flap, spawn, and gap uncertainties
                for spawn in [False, True]:
                    # Compute transition probability for spawning and not spawning
                    if spawn:
                        prob_trans = p_flap * p_spawn * p_gap
                    else:
                        prob_trans = p_flap * (1 - p_spawn)
                    # Create a copy of the next state variables to modify for the candidate next state
                    ds_candidate = ds_next.copy()
                    hs_candidate = hs_next.copy()
                    # If a new obstacle spawns, add it to the next state and compute the transition probability
                    if spawn:
                        ds_candidate[-1] = s
                        for new_gap in C.S_h:
                            hs_candidate[-1] = new_gap
                            next_state = (y_next, v_next, *ds_candidate, *hs_candidate)
                            if next_state in state_to_index:
                                j = state_to_index[next_state]
                                P[i, j, l] += prob_trans
                    else:   # If no new obstacle spawns, just compute the next state and update the transition probability
                        next_state = (y_next, v_next, *ds_candidate, *hs_candidate)
                        if next_state in state_to_index:
                            j = state_to_index[next_state]
                            P[i, j, l] += prob_trans
    # Return the transition probability matrix
    return P

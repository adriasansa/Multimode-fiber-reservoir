import numpy as np
import random
np.random.seed(41) # set the random seed

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import Strawberry Fields
import strawberryfields as sf
from strawberryfields.ops import *

def full_dm(sf_state, num_Modes, cutoff):
    """
    Convert a Strawberry Fields state into a full D x D density matrix.
    """
    dm_tensor = sf_state.dm()  # shape: (cutoff,)* (2*num_Modes)
    D = cutoff ** num_Modes
    rho = dm_tensor.reshape(D, D)
    return rho

def pure_state_fidelity_from_dm(rho, sigma):
    """
    Fidelity if one state is pure, given as density matrices.
    Here we use the identity F = Tr(rho sigma).
    """
    rho = np.asarray(rho, dtype=complex)
    sigma = np.asarray(sigma, dtype=complex)

    # Symmetrize a bit to kill numerical noise
    rho   = 0.5 * (rho + rho.conj().T)
    sigma = 0.5 * (sigma + sigma.conj().T)

    # Tr(rho sigma) = sum_ij rho_ij sigma_ji = sum(rho * sigma.T)
    F = np.sum(rho * sigma.T)
    return float(np.real(F))

def unitary_Calculation(num_Modes):
    """
    Calculates a random unitary matrix based on interferometer mesh (sketchy adria stuff though)
    """
    random_Parameters = np.zeros([num_Modes, 2, num_Modes + 1]) # Not optimal, ~1/2 are unused
            
    boson_sampling_interferometer = sf.Program(num_Modes)

    with boson_sampling_interferometer.context as q:
        for i in range(num_Modes + 1): #Layer
            if i % 2 == 0: # Even (inlcuding 0)
                j = 0
                while 2*j+1 <= (num_Modes - 1):
                    BSgate(random.uniform(0, 1), random.uniform(0, 1))| (q[2*j], q[2*j+1])
                    j += 1 
            else: # Odd 
                j = 0
                while 2*j+2 <= (num_Modes - 1):
                    BSgate(random.uniform(0, 1), random.uniform(0, 1))| (q[2*j+1], q[2*j+2])
                    j += 1 

    # Compiling the circuit
    prog_unitary = sf.Program(num_Modes)
    prog_unitary.circuit = boson_sampling_interferometer.circuit
    prog_compiled = prog_unitary.compile(compiler="gaussian_unitary")
    S = prog_compiled.circuit[0].op.p[0]
    U = S[:num_Modes, :num_Modes] + 1j*S[num_Modes:, :num_Modes]
    # print("Inteferometer unitary compiled.")
    return U

def initial_state(encoding, num_Modes, num_Photons):
    # initialize a 4 mode program
    boson_sampling = sf.Program(num_Modes)

    with boson_sampling.context as q:
        # prepare the input fock states, 4 channels with 1 photon.
        # S = Sgate(1) #Squeezed
        S = Fock(1)  #Fock
        for i in range(num_Modes):
            if (i+1) <= num_Photons:
                S | q[i]
            else:
                Vac | q[i]

        # rotation gates -> Random initialization
        for i in range(2):
            BSgate(encoding[i], encoding[i+2])| (q[i], q[i+2])
            # Rgate(encoding[i])  | q[i]

    return boson_sampling

def variation_state(encoding, U_init, num_Modes, num_Photons):
    """
    Generates a different state by passing an arbitrary matrix over just 4 modes
    """
    boson_sampling = initial_state(encoding, num_Modes, num_Photons)

    with boson_sampling.context as q:
        Interferometer(U_init) | (q[0], q[1], q[2], q[3])

    return boson_sampling

def bs_program(encoding, U_init, R_resservoir, num_Modes, num_Photons):
    """
    Boson sampling by arbitrary unitary over all modes
    """
    boson_sampling =  variation_state(encoding, U_init, num_Modes, num_Photons)

    with boson_sampling.context as q:    
        Interferometer(R_resservoir) | q

    return boson_sampling


def boson_Sampling_Run(parameters, U_init, U_resservoir, measurement = "Fock", num_Modes = 5):
    """
    Runs the simulation, 3 instances in order to get the states of the initial state, the variation, and the probabilities after the reservoir.
    """
    num_Photons = 2

    cutoff_dim = num_Photons + 1
    eng = sf.Engine(backend="fock", backend_options={"cutoff_dim": cutoff_dim})
    eng2 = sf.Engine(backend="fock", backend_options={"cutoff_dim": cutoff_dim})
    eng3 = sf.Engine(backend="fock", backend_options={"cutoff_dim": cutoff_dim})

    instance  = eng.run ( initial_state(parameters, num_Modes, num_Photons)                    )
    instance2 = eng2.run( variation_state(parameters, U_init, num_Modes, num_Photons)          )
    instance3 = eng3.run( bs_program(parameters, U_init, U_resservoir, num_Modes, num_Photons) )

    state = instance.state
    state2 = instance2.state
    probs = instance3.state.all_fock_probs()

    rho_after  = full_dm(state,  num_Modes, cutoff_dim) # density matrix of initial state
    rho_before = full_dm(state2, num_Modes, cutoff_dim) # density martix of variation state

    fidelity = pure_state_fidelity_from_dm(rho_after, rho_before)
    # Returns probability list after the reservoir and fidelity between the two initial states
    return probs, fidelity 
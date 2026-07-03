"""
PPP-Personal Programming Project
- a part of M.Sc. in Computational Materials Science
Topic -IMPLEMENTATION OF ADAPTIVE MESH REFINEMENT AND MONOLITHIC SOLVERS FOR PHASE FIELD BRITTLE FRACTURE PROBLEMS IN FEniCSx
Author - Fenil Lathiya (68707)
"""
###############################################################################
# Importing required libraries
###############################################################################

import math, logging
import numpy as np
from mpi4py import MPI

###############################################################################

def mtrl_parameters():
    '''
    Function to input material parameters
    Input: nil
    Output: Lame parameters: lmda -> lambda in Pa and mu -> mu in Pa
            K -> Bulk modulus in Pa
    '''
    # # Young's Modulus in MPa
    E =  210e3
    # Poisson's ratio (no units)
    nu = 0.3
    # lambda parameter in Pa
    l = (E*nu) / ((1+nu)*(1-2*nu))
    #  mu parameter in Pa
    mu = E / (2*(1+nu))
    # Bulk modulus in Pa
    K = (2.0/3.0)*mu + l
    return l, mu, K

###############################################################################

def fracture_parameters():
    '''
    Function to input fracture parameters
    Input: nil
    Output: G_cr -> critical energy release rate in MPa mm
            l -> characteristic length scale in mm
            total_u -> total loading displacement in mm
            delta_u_b4frac -> displacement step before fracture in mm
            delta_u_atfrac -> displacement step during fracture in mm
            k -> regularization parameter
    '''
    # critical energy release rate in N/mm or MPa mm
    G_cr = 5
    # characteristic length scale parameter (model parameter) in mm
    l = 0.1#linesearch
    # total displacement in mm
    total_u = 0.1
    # load increment steps before fracture in mm
    delta_u = 1e-3 #for 1e-5
    # regularization parameter
    k = 1e-10
    
    return G_cr, l, total_u, delta_u, k

###############################################################################

def log_info(information,logger):
    '''
    Function to log useful data to the log file
    Input: nil
    Operation: log INFO to log file
    Output: nil
    '''
    if (MPI.COMM_WORLD.rank ==0):
        logger.info(information)
    return

###############################################################################

def log_setup(outputfoldername):
    '''
    Function to create a custom logger (to differentiate from the logger in DOLFINx)
    Input: output folder name
    Output: custom set-up logger
    '''
    my_logger = logging.getLogger("my_logger")
    fhandler = logging.FileHandler(f"{outputfoldername}Simulation-data.log", mode ='w',encoding= "utf-8")
    fformatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fhandler.setFormatter(fformatter)
    my_logger.setLevel(logging.INFO)
    my_logger.addHandler(fhandler)
    
    return my_logger

###############################################################################

def bracket_operator_plus(x):
    '''
    Function to implement positive bracket operator
    Input: Value (Here trace of strain tensor)
    Output: Bracket value
    '''
    return 0.5*(x+abs(x))

###############################################################################

def bracket_operator_minus(x):
    '''
    Function to implement negative bracket operator
    Input: Value (Here trace of strain tensor)
    Output: Bracket value
    '''
    return 0.5*(x-abs(x))

###############################################################################

def degradation_fn(x_d):
    '''
    Degradation function g(d)
    Input: Value of the fracture phase field variable d
    Output: Calculated value of g(d) (fracture degradation function)
    '''
    return (1.0-x_d)**2

###############################################################################


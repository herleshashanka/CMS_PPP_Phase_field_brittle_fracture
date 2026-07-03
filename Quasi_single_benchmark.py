"""
PPP-Personal Programming Project
- a part of M.Sc. in Computational Materials Science
Topic -IMPLEMENTATION OF ADAPTIVE MESH REFINEMENT AND MONOLITHIC SOLVERS FOR PHASE FIELD BRITTLE FRACTURE PROBLEMS IN FEniCSx
Author - Fenil Lathiya (68707)

Code for Quasi-monolithic approach 
"""

###############################################################################
# importing required libraries
###############################################################################

import os
import dolfinx.fem.petsc
import dolfinx.nls.petsc
from dolfinx import fem, io, nls, log, mesh
from dolfinx.io import gmsh as gmshio
import basix
import basix.ufl
import ufl
import numpy as np
from petsc4py.PETSc import ScalarType
from petsc4py import PETSc
from mpi4py import MPI
from myfunctionsst import  mtrl_parameters, fracture_parameters, degradation_fn, \
    bracket_operator_plus, bracket_operator_minus, log_info, log_setup
                            
###############################################################################
# results folder creation and Log file creation
###############################################################################

simulation_number = 3
outputfoldername = f"./results_brittlefracture_simno-{simulation_number}/"

# create folder and handle exceptions to prevent error if folder already available
if (MPI.COMM_WORLD.rank == 0):
    try:
        os.mkdir(outputfoldername)
    except:
        pass

MPI.COMM_WORLD.Barrier()

# creating logger (to differentiate from the default logger in DOLFINx)
my_logger = log_setup(outputfoldername)
    
# begin stopwatch
MPI.COMM_WORLD.Barrier()
start_time = MPI.Wtime()

log_info("Simulation started.", my_logger)
log_info(f"Simulation number: {simulation_number}",my_logger)

###############################################################################
# loading a 2D mesh - Single Edge Notched shear (SENP) specimen discretized with quadrilateral elements
###############################################################################
'''
meshfilename = "Senp_locally_refined.msh"

if meshfilename.endswith(".msh"):
    
    # dmesh -> DOLFINxmesh, ct -> cell_tags, ft -> facet_tags
    mesh_data = gmshio.read_from_msh(meshfilename, MPI.COMM_WORLD, rank=0, gdim=2)
    dmesh = mesh_data.mesh
    ct = mesh_data.cell_tags
    ft = mesh_data.facet_tags
    
elif meshfilename.endswith(".xdmf"):

    # dmesh -> DOLFINxmesh, ct -> cell_tags, ft -> facet_tags
    with io.XDMFFile(MPI.COMM_WORLD, meshfilename , "r") as file:
        dmesh = file.read_mesh(name = "Grid")
        ct = file.read_meshtags(dmesh, name ="Grid_cells")
        dmesh.topology.create_connectivity(dmesh.topology.dim-1, dmesh.topology.dim)
        ft = file.read_meshtags(dmesh, name ="Grid_facets")

else:
    
    raise ValueError("Only .msh or .xdmf file formats for meshes are supported!")
'''
# -------------------------------------------------------------------------
# Single-element-style benchmark mesh:
# 1 mm x 1 mm square, divided into two triangular elements
# -------------------------------------------------------------------------

dmesh = mesh.create_unit_square(
    MPI.COMM_WORLD,
    1,
    1,
    cell_type=mesh.CellType.triangle
)

ct = None
ft = None
    
log_info("Mesh loaded.",my_logger)

###############################################################################
# creating mixed element function space, test functions and solution vectors
###############################################################################

# function elements P->mechanics field (vector), S->fracture field (scalar), R-> history field (scalars)
P = basix.ufl.element("CG", dmesh.basix_cell(), 1, shape=(dmesh.geometry.dim,))
S = basix.ufl.element("CG", dmesh.basix_cell(), 1)
R = basix.ufl.element("DG", dmesh.basix_cell(), 0)
# mixed element
mix = basix.ufl.mixed_element([P,S])
# create a function space consisting of a mixed element at each node
V = fem.functionspace(dmesh,mix)
# create a separate function space for history variable
W = fem.functionspace(dmesh,R)
# test functions du->mechanics field, dd->fracture field
du , dd = ufl.TestFunctions(V)
# mixed solution vector creation, sol-> n+1 th load increment step, solold-> n th time step (previous)
sol = fem.Function(V)
solold = fem.Function(V)
# history variable vector creation
H = fem.Function(W)
Hold = fem.Function(W) # history field at the previous time step
# individual solution vectors at n+1 step, u-> mechanics field, d-> fracture field
u, d = ufl.split(sol)
# individual solution vectors at n th step, uold-> mechanics field, dold-> fracture field
uold, dold = ufl.split(solold)

log_info("Function spaces and required vectors created.",my_logger)

###############################################################################
# initializing parameters
###############################################################################

# material parameters:
# Lame parameters: lmda -> lambda in MPa and mu -> mu in MPa
# K -> Bulk modulus in MPa
lmda, mu, K = mtrl_parameters()

# fracture parameters:
# G_cr -> critical energy release rate in MPa mm
# l -> characteristic length scale in mm
# total_u -> total loading displacement in mm
# delta_u_b4frac -> displacement step before fracture in mm
# delta_u_atfrac -> displacement step during fracture in mm
# k -> regularization parameter

G_cr, l, total_u, delta_u, k =fracture_parameters()

log_info(f"Parameters: \n\nLame-Lambda :\t{lmda} MPa\nLame-mu :\t{mu} MPa \nBulk modulus (K) :\t{K} MPa \
          \nCritical energy release rate (G_cr) :\t{G_cr} MPa mm \nCharacteristic length scale (l) :\t{l} mm\
          \nRegularization parameter (k) :\t{k} \nTotal displacement :\t{total_u} mm\n displacement step :\t{delta_u} mm ",my_logger)

###############################################################################
# initializing boundary conditions
###############################################################################
    
# function for returning facets in the top edge
def top(x):
    return np.isclose(x[1],1)
# function for returning facets in the bottom edge
def bot(x):
    return np.isclose(x[1],0)

###############################################################################
# creating subspaces to obtain nodal dofs of the fields to apply boundary conditions
###############################################################################

# subspace of mechanics field, accessing all components of u 
V0,_ = V.sub(0).collapse()
# subspace of mechanics field, accessing u along x-direction
V01, _ = V.sub(0).sub(0).collapse()
# subspace of mechanics field, accessing u along y-direction
V02, _ = V.sub(0).sub(1).collapse()
# subspace of fracture field, accessing d
V1,_ = V.sub(1).collapse()

# obtain corresponding facets as per the requirement
bot_facets = mesh.locate_entities_boundary(dmesh, 1, bot)
top_facets = mesh.locate_entities_boundary(dmesh, 1, top)

# obtain dofs on the corresponding facets using the subspaces
# on bottom face all components of u are chosen
bot_dofs = fem.locate_dofs_topological((V.sub(0),V0), 1, bot_facets)
# on top face only x-component of u is chosen
top_dofs = fem.locate_dofs_topological((V.sub(0).sub(0),V01), 1, top_facets)
# on top face only y-component of u is chosen
top_dofs_y = fem.locate_dofs_topological((V.sub(0).sub(1),V02), 1, top_facets)

# expression for defining values to the corresponding boundary conditions
# boundary values values needed for bottom face
u_bot = fem.Function(V0)
u_botval = fem.Constant(dmesh,np.array([0.0,0.0], dtype=ScalarType))
u_botexpr = fem.Expression(u_botval,V0.element.interpolation_points)
u_bot.interpolate(u_botexpr)
# boundary values values needed for top face
u_top = fem.Function(V01)
u_topval = fem.Constant(dmesh,ScalarType(0))    
u_topexpr = fem.Expression(u_topval,V01.element.interpolation_points)
u_top.interpolate(u_topexpr)
# boundary values values needed for top face
u_topy = fem.Function(V02)
u_topyval = fem.Constant(dmesh,ScalarType(0))    
u_topyexpr = fem.Expression(u_topyval,V02.element.interpolation_points)
u_topy.interpolate(u_topyexpr)

# defining dirichlet boundary condition on the bottom face, all components of u=0 (fixed)
bc_ubot = fem.dirichletbc(u_bot,bot_dofs,V.sub(0))
# defining dirichlet boundary condition on the top face, for applying load increments along x
bc_utop = fem.dirichletbc(u_top, top_dofs, V.sub(0).sub(0))
# defining dirichlet boundary condition on the top face, for applying uy=0
bc_utopy = fem.dirichletbc(u_topy, top_dofs_y, V.sub(0).sub(1))

# defining tractions - (Neumann Boundary Conditions) - zero tractions on the boundary
t_bar = fem.Constant(dmesh,np.array([0.0,0.0],dtype=ScalarType))

###############################################################################
# defining other required components 
###############################################################################

# defining body forces - zero body forces
b = fem.Constant(dmesh,np.array([0.0,0.0],dtype=ScalarType))
# facet normal (will be required for computation of forces)
n = ufl.FacetNormal(dmesh)

# boundary integral for calculating forces along traction applied surfaces
# should be defined as top surface(in this case) in gmsh (also can be defined using FEniCSx cmds)
#botom line - id - 1
#top line - id - 2
#crack upper line - id - 31
#crack bot line - id -1- 32
#surface - id - 4
'''
ds_top = ufl.Measure(integral_type='ds', domain=dmesh, subdomain_data=ft, subdomain_id=2)  
'''
# -------------------------------------------------------------------------
# Create top boundary marker manually for force calculation
# -------------------------------------------------------------------------

fdim = dmesh.topology.dim - 1

top_facets_for_tag = mesh.locate_entities_boundary(dmesh, fdim, top)

top_facets_for_tag = np.asarray(top_facets_for_tag, dtype=np.int32)
top_values = np.full_like(top_facets_for_tag, 1, dtype=np.int32)

sort_order = np.argsort(top_facets_for_tag)

ft = mesh.meshtags(
    dmesh,
    fdim,
    top_facets_for_tag[sort_order],
    top_values[sort_order]
)

ds_top = ufl.Measure(
    integral_type="ds",
    domain=dmesh,
    subdomain_data=ft,
    subdomain_id=1
)

log_info("Boundary conditions, traction vectors and body force vectors defined.",my_logger)

###############################################################################
# defining constitutive and kinematical relations
###############################################################################

def To2D(A):
    return ufl.as_tensor([[ A[0,0], A[0,1]],
                          [ A[1,0], A[1,1]] ])

def To3D(A):
    return ufl.as_tensor([[ A[0,0], A[0,1],  0],
                       [ A[1,0], A[1,1],  0],
                       [  0,       0,     0]])


def invariants_principal(A):
    i1 = ufl.tr(A)
    i2 = (ufl.tr(A)**2 - ufl.tr(A * A)) / 2
    i3 = ufl.det(A)
    return i1, i2, i3


def eigenstate2(A):
    if ufl.shape(A) != (2, 2):
        raise RuntimeError(f"Tensor A of shape {ufl.shape(A)} != (2, 2) is not supported!")
    eps = 3.0e-16
    #
    A = ufl.variable(A)
    #
    # --- determine eigenvalues λ0, λ1
    #
    I1, _, _ = invariants_principal(A)
    #
    Δ = (A[0, 0] - A[1, 1])**2 + 4 * A[0, 1] * A[1, 0]  # = I1**2 - 4 * I2
    # Avoid dp = 0 and disc = 0, both are known with absolute error of ~eps**2
    # Required to avoid sqrt(0) derivatives and negative square roots
    Δ += eps**2
    # sorted eigenvalues: λ0 <= λ1
    λ = (I1 - ufl.sqrt(Δ)) / 2, (I1 + ufl.sqrt(Δ)) / 2
    #
    # --- determine eigenprojectors E0, E1
    #
    E = [ufl.diff(λk, A).T for λk in λ]

    return λ, E

def spectral_positive_part(T):
    if ufl.shape(T) == (2, 2):
        eig, eig_vec = eigenstate2(T)
        T_p = bracket_operator_plus(eig[0]) * eig_vec[0]
        T_p += bracket_operator_plus(eig[1]) * eig_vec[1]
    '''For 3D
    else:
        eig, eig_vec = eigenstate3(T)
        T_p = bracket_operator_plus(eig[0]) * eig_vec[0]
        T_p += bracket_operator_plus(eig[1]) * eig_vec[1]
        T_p += bracket_operator_plus(eig[2]) * eig_vec[2]'''

    return T_p


def spectral_negative_part(T):
    if ufl.shape(T) == (2, 2):
        eig, eig_vec = eigenstate2(T)
        T_p = bracket_operator_minus(eig[0]) * eig_vec[0]
        T_p += bracket_operator_minus(eig[1]) * eig_vec[1]
    ''' For 3D
    else:
        eig, eig_vec = eigenstate3(T)
        T_p = bracket_operator_minus(eig[0]) * eig_vec[0]
        T_p += bracket_operator_minus(eig[1]) * eig_vec[1]
        T_p += bracket_operator_minus(eig[2]) * eig_vec[2]'''
    return T_p

# infinitesimal strain tensor
def epsilon(x_u):
    return ufl.sym(ufl.grad(x_u))


#### for switching to Amor/Miehe split, comment corrsponding split part###
''' only Miehe Split is considered for this work, Amor split is kept for split exploration in future'''
# stress tensor
def sigma(x_u, x_d):
    '''AMOR split
    eps = epsilon(x_u)
    eps=To3D(eps)
    dev_epsilon = eps - ( (1/3)*ufl.tr(eps)*To3D(ufl.Identity(len(x_u))) )
    stress3d= (degradation_fn(x_d)+ k) * ( (lmda+mu)*bracket_operator_plus(ufl.tr(epsilon(x_u)))*To3D(ufl.Identity(len(x_u))) + 2*mu*dev_epsilon ) +\
            (lmda+mu)* bracket_operator_minus(ufl.tr(epsilon(x_u))) *To3D(ufl.Identity(len(x_u)))  # Deviator split
    return To2D(stress3d)'''

    '''Miehe split'''
    eps = epsilon(x_u)
    eps_P = spectral_positive_part(eps)
    eps_N = spectral_negative_part(eps)
    return (degradation_fn(x_d)+ k)*(lmda*bracket_operator_plus(ufl.tr(eps))*ufl.Identity(len(u)) + 2 * mu * eps_P) +\
        (lmda*bracket_operator_minus(ufl.tr(eps))*ufl.Identity(len(u)) + 2 * mu * eps_N)

###############################################################################
# defining fracture related expressions
###############################################################################

# tensile part of elastic strain energy density
def psi_e(x_u):
    '''AMOR SPLit
    eps = epsilon(x_u)
    eps=To3D(eps)
    dev_epsilon = eps - ( (1/3)*ufl.tr(eps)*To3D(ufl.Identity(len(x_u))) )
    return 0.5*(lmda+mu)*(bracket_operator_plus(ufl.tr(epsilon(x_u))))**2 + mu*ufl.inner(dev_epsilon,dev_epsilon)'''

    ''' Miehe split'''
    eps = epsilon(x_u)
    eps_P = spectral_positive_part(eps)
    return 0.5 * lmda*bracket_operator_plus(ufl.tr(eps))**2 + mu * ufl.inner(eps_P, eps_P)
    
# History field variable
def H(x_uold,x_u,x_Hold):
    return ufl.conditional(ufl.gt(psi_e(x_u),x_Hold),psi_e(x_u),x_Hold)

log_info("Constitutive relations and fracture related expressions defined.",my_logger)

###############################################################################
# defining the variational form (monolithic)
###############################################################################

# mechanics field variational form
mech = ufl.inner(sigma(u, dold),epsilon(du))*ufl.dx - ufl.dot(b,du)*ufl.dx - ufl.dot(t_bar,du)*ds_top
''' Use below form for work with Pure Monolithic case(divergence may occur with non-linerities)'''
#mech = ufl.inner(sigma(u, d),epsilon(du))*ufl.dx - ufl.dot(b,du)*ufl.dx - ufl.dot(t_bar,du)*ds_top

# fracture field variational form
frac = G_cr*l*ufl.dot(ufl.grad(d),ufl.grad(dd)) *ufl.dx + ((G_cr/l) + 2*H(uold,u,Hold))*ufl.inner(d,dd) * ufl.dx - 2*dd*H(uold,u,Hold) *ufl.dx

# combined variational form
F = mech + frac

log_info("Variational forms created.",my_logger)

###############################################################################
# Formulation of the problem
###############################################################################

# problem creation
problem = dolfinx.fem.petsc.NewtonSolverNonlinearProblem(F,sol,[bc_ubot, bc_utop, bc_utopy])

###############################################################################
# Initialize solver and set parameters
###############################################################################

# solver creation - nonlinear solver - newton solver
solver = dolfinx.nls.petsc.NewtonSolver(MPI.COMM_WORLD,problem)
# newton solver parameters
# convergence criterion - incremental tolerance (or residual tolerance)
solver.convergence_criterion = "incremental"
# set relative tolerance
solver.rtol = 1e-6
# set absolute tolerance
solver.atol = 1e-6
# set max iterations
solver.max_it = 100
# krylov subspace solver parameters
ksp = solver.krylov_solver
opts = PETSc.Options()
option_prefix = ksp.getOptionsPrefix()
# using direct solver with LU preconditioner
opts[f"{option_prefix}ksp_type"] = "preonly"
opts[f"{option_prefix}pc_type"] = "lu"
opts[f"{option_prefix}pc_factor_mat_solver_type"] = "mumps"
ksp.setFromOptions()

# uncomment below lines to know about the residual and convergence status at each solution step
# visible only in console (will not be logged in log file)
#if (MPI.COMM_WORLD.rank ==0):
#    log.set_log_level(log.LogLevel.INFO)

log_info("PETSc problem created and solver parameters set.",my_logger)

###############################################################################
# general initializations
###############################################################################

# some useful variables initialization
# displacement loading parameter
load = 0

# initializing u, d, uold, dold, aold, vold for problem solving and results saving
u = sol.sub(0)
d = sol.sub(1)
uold = solold.sub(0)
dold = solold.sub(1)

# initializing expressions for saving stress tensor
V_stress = fem.functionspace(dmesh, ("DG", 0, (dmesh.geometry.dim, dmesh.geometry.dim)))
stress_expr = fem.Expression(sigma(u, dold), V_stress.element.interpolation_points)
stress_val = fem.Function(V_stress)
# initializing expressions for saving strain tensor
V_strain = fem.functionspace(dmesh, ("DG", 0, (dmesh.geometry.dim, dmesh.geometry.dim)))
strain_expr = fem.Expression(epsilon(u), V_strain.element.interpolation_points)
strain_val = fem.Function(V_strain)

#output result files initializations and saving initial state
out_u = io.XDMFFile(dmesh.comm,f"{outputfoldername}deformation.xdmf","w")
out_u.write_mesh(dmesh)
out_d = io.XDMFFile(dmesh.comm,f"{outputfoldername}fracture_phase_field_variable.xdmf","w")
out_d.write_mesh(dmesh)
out_stress = io.XDMFFile(dmesh.comm,f"{outputfoldername}stress_tensor.xdmf","w")
out_stress.write_mesh(dmesh)
out_strain = io.XDMFFile(dmesh.comm,f"{outputfoldername}strain_tensor.xdmf","w")
out_strain.write_mesh(dmesh)
FvsD = open(f"{outputfoldername}ForceVsdisplacement.txt","w")


###############################################################################
# Loading and saving results to ./results_fatiguefracture_simno-{simulation_number}/
###############################################################################

log_info("Time stepping started.",my_logger)

while load <= 1:

    u_topyval.value = load * total_u
    u_topy.interpolate(u_topyexpr)    
    
    # exception handling for situations when newton solver does not converge    
    try:
        r = solver.solve(sol)   # r = [convergence iterations, converge status(true or false)]
        assert r[1]
    except:
        if(MPI.COMM_WORLD.rank ==0):
            my_logger.error("Newton Solver did not converge!.")
            print("Newton Solver did not converge!.")
        break
        
    # # uncomment for logging no. of Newton solver iterations at each load step
    log_info(f"Iterations: {r[0]}  Displacement : {load*total_u}",my_logger)

    # update History field variable
    H_expr = fem.Expression(ufl.conditional(ufl.gt(psi_e(u),Hold),psi_e(u),Hold),W.element.interpolation_points)
    Hold.interpolate(H_expr)
    Hold.x.scatter_forward()
    
    # bounding d value to be between 0 and 1 # not necessary given the problem formulation ?????
    interimp = sol.sub(1).collapse()
    interimp.x.array [interimp.x.array < 0] = 0
    interimp.x.array [interimp.x.array > 1] = 1
    sol.sub(1).interpolate(interimp)
    sol.x.scatter_forward()
    
    # updating u, d for next iteration
    solold.x.array[:] = sol.x.array  
    solold.x.scatter_forward()
    
    #if round(load*1e4) % 10 == 0:
    # calculation of strain tensor and stress tensor
    strain_val.interpolate(strain_expr)
    strain_val.x.scatter_forward()
    stress_val.interpolate(stress_expr)
    stress_val.x.scatter_forward()

    # calculation of reaction force at the traction boundary (post processed stress)
    tractions = ufl.dot(sigma(u,d),n)
    forcex = fem.assemble_scalar(fem.form(tractions[0]*ds_top))
    forcex = MPI.COMM_WORLD.reduce(forcex,op=MPI.SUM,root=0)
    forcey = fem.assemble_scalar(fem.form(tractions[1]*ds_top))
    forcey = MPI.COMM_WORLD.reduce(forcey,op=MPI.SUM,root=0)
    
    '''Refer report for understanding difference between both calculation method'''
    '''
    # calculation of reaction force at the traction boundary by internal forces
    residual_force = fem.assemble_vector(fem.form(mech))
    rfx= residual_force.array[top_dofs[0]]
    rfy= residual_force.array[top_dofs_y[0]]
    #
    rfx_local = np.sum(residual_force.array[top_dofs[0]])
    rfy_local = np.sum(residual_force.array[top_dofs_y[0]])
    #
    forcex = MPI.COMM_WORLD.allreduce(rfx_local, op=MPI.SUM)
    forcey = MPI.COMM_WORLD.allreduce(rfy_local, op=MPI.SUM)
    '''

    if (MPI.COMM_WORLD.rank ==0):
	    FvsD.write(str(load*total_u) + "\t")
	    FvsD.write(str(forcex) + "\t")
	    FvsD.write(str(forcey) + "\n")
	
    # saving results of other quantities
    out_u.write_function(sol.sub(0).collapse(),load*total_u)
    out_d.write_function(sol.sub(1).collapse(),load*total_u)
    out_stress.write_function(stress_val,load*total_u)
    out_strain.write_function(strain_val,load*total_u)
    
    # incrementing load step
    load += delta_u
    #
    
# closing the files to enable access to files after the program ends
out_u.close()
out_d.close()
out_stress.close()
out_strain.close()
FvsD.close()

# end stopwatch
MPI.COMM_WORLD.Barrier()
end_time = MPI.Wtime()

log_info(f"Elapsed time: {end_time-start_time} s.",my_logger)
print(f"Elapsed time: {end_time-start_time} s.")
log_info("Simulation completed.",my_logger)


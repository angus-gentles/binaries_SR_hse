#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DFT+U Bayesian Optimization Framework for Band Gap Tuning.

This script implements a complete Bayesian optimization workflow for optimizing
Hubbard U parameters in DFT+U calculations to match target electronic properties.

Key features:
- Multi-compound, multi-parameter simultaneous optimization
- Weighted loss function combining bandgap and band structure accuracy
- Automatic VC-relaxation for variable U parameter sets
- HSE reference data comparison
- Convergence checking with iteration stopping criteria
- Detailed CSV logging of optimization history

Workflow:
1. Parse command-line arguments for optimization settings
2. Initialize Bayesian optimizer with parameter bounds
3. For each iteration:
   a. Suggest new U parameter values using GP-UCB acquisition function
   b. Perform DFT+U calculations with new U parameters
   c. Extract bandgap and band structure metrics
   d. Calculate weighted loss comparing to HSE targets
   e. Register results with optimizer
   f. Check for convergence
4. Export final results and optimization history to CSV

Author: aget (2023)
Modified for publication: 2026

Command-line Usage:
    python dftu_bayes_vc-relax.py [options]

Example:
    python dftu_bayes_vc-relax.py --compounds InAs GaAs --alpha1 0.5 --alpha2 0.5 \\
        --iteration 50 --bandgaps 0.3484 0.1438 --uchosen In-5p As-4p Ga-4p
"""
import numpy as np
import os  # Directory handling

from QE_calculation import Calculation, U_calculation
from get_eigs_xml import *
import argparse
from bayes_new import Bayesian_3way, wieghts_band, delta_bands, plot_graph_scatter, plot_complex_line, k_sorted

# ===== COMMAND-LINE ARGUMENT PARSING =====
parser = argparse.ArgumentParser(description='DFT+U Bayesian Optimization Parameters')

# Band structure sensitivity parameters
parser.add_argument('--br', dest='br', nargs='+', type=int, default=(2,2),
                    help='Band range: (valence_bands, conduction_bands) for loss calculation')
parser.add_argument('--kappa', dest='kappa', type=float, default=5, help="Exploration-exploitation parameter for Bayesian optimization")
parser.add_argument('--alpha1', dest='alpha1', type=float, default=0.5, help="Weight for bandgap error in loss function")
parser.add_argument('--alpha2', dest='alpha2', type=float, default=0.5, help="Weight for band structure error in loss function")
parser.add_argument('--csvfilehandle', dest='csvfilehandle', type=str, default='data.csv', help="CSV file handle for logging optimization history")
parser.add_argument('--threshold', dest='threshold', type=float, default=0.0001, help="Convergence threshold for stopping criteria")
parser.add_argument('--urange', dest='urange',nargs='+', type=int, default=(-10,10), help="Range of U values for optimization")
#parser.add_argument('--import_kpath', dest='import_kpath', type=bool, default=False)
parser.add_argument('--elements', dest='elements',nargs='+', type=str, default=('In', 'As'), help="List of elements in the compounds being optimized")
parser.add_argument('--compounds',dest='compounds',nargs='+',type=str, default=('InAs'), help="List of compounds being optimized")
parser.add_argument('--iteration', dest='iter', type=int, default=50, help="Number of optimization iterations")
parser.add_argument('--uchosen',dest='uchosen',nargs='+',type=str, default=('In-5p','As-4p'), help="List of chosen U parameters for optimization")
parser.add_argument('--ustart',dest='ustart',nargs='+',type=str,default=['None'], help="Starting values for U parameters")
parser.add_argument('--bandgaps',dest='bandgaps',nargs='+',type=float,default=[0.3484], help="Target bandgaps for optimization")
parser.add_argument('--projectors',dest='projectors',type=str,default='ortho-atomic', help="Type of projectors used in DFT+U calculations")


args = parser.parse_args()
k=args.kappa
a1 = args.alpha1
a2 = args.alpha2
urange = tuple(args.urange)
br = tuple(args.br)
#import_kpath = args.import_kpath
elements = tuple(args.elements)
iteration = args.iter
compounds=tuple(args.compounds)
threshold=args.threshold
keys_all=list(args.uchosen)
csv_filehandle=args.csvfilehandle
ustart_init=args.ustart
bandgaps=np.array(args.bandgaps)
projectors=args.projectors

# ===== PARAMETER SETUP =====
print('Bandgap weight (alpha1):', a1, ' Band structure weight (alpha2):', a2)

# Initialize starting U values
if ustart_init[0]=='None':
    U_ar=np.zeros(len(keys_all))
elif len(ustart_init)!=len(keys_all):
    U_ar=np.zeros(len(keys_all))
    print('wrong number of starting u values specified, so just using zeros')
else:
    U_ar=np.array(ustart_init,dtype=float)
p_bounds_array=[]
for i in range(len(keys_all)):
    p_bounds_array.append(list(urange))

# Target properties: [bandgap, band_difference, lattice (not optimized)]
perf_vals=np.zeros((len(compounds),3))
perf_vals[:,0]=bandgaps  # Set target bandgaps

# Create pbounds dictionary for Bayesian optimizer
pbounds={}
for i, key in enumerate(keys_all):
    pbounds[key]=p_bounds_array[i]

# ===== LOAD HSE REFERENCE DATA =====
# Load pre-calculated HSE band structures for comparison
hse_paths=[]
output_keys=[]
for i in compounds:
    # Load HSE band structure from XML file
    hse_paths.append(eigs_xml_LGX(os.path.join(os.getcwd(),'%s.hse.xml'%i)))
    output_keys.append(['Eg_%s'%i,'del_%s'%i,'a_%s'%i])
output_keys=np.array(output_keys)
all_el=[]
for j,comp in enumerate(compounds):
    twix=[]
    for el in elements:
        if el in comp: twix.append(el)
    all_el.append(tuple(twix))
all_el=tuple(all_el)
obj=0

titles=np.append(keys_all,np.append(output_keys.flatten(),'loss'))

# ===== INITIALIZE BAYESIAN OPTIMIZER =====
# Initialize with parameter bounds, weights, and target values
bayesianOpt = Bayesian_3way(pbounds, np.array([a1,a2,0]), targets=perf_vals, 
                            titles=titles, filehandle=csv_filehandle)

# Define k-point paths for band structure calculations
short_kpath=[[0.5,0.5,0.5],[0.,0.,0.],[0.,1.,0.]]
short_kper=[6,6,1]

long_kpath=[[0.5,0.5,0.5],[0.,0.,0.],[0.,1,0.],[0.25,1,0.25],[0.5,1.,0.],[0.75,0.75,0.]]
long_kper=[90,100,40,40,40,1]

# Initialize U parameters dictionary with starting values
U_all={}
for l in range(len(keys_all)):
    U_all[keys_all[l]]=U_ar[l]
    
# ===== MAIN OPTIMIZATION LOOP =====
for i in range(iteration):
    U={}
    calcs=[]
    # Create calculation objects for each compound
    for j,binary in enumerate(compounds): 
        this={}
        # Map U parameters to elements in this compound
        for l,key in enumerate(keys_all):
            for el in all_el[j]:
                if el in key: this[key]=U_all[key]
        U[binary]=this
        calcs.append(U_calculation(U[binary], binary, all_el[j],
                                num_procs=16,
                                topdir=os.path.join(os.getcwd()),
                                calcdir='intermediate', nbnd=20, projectors=projectors))
        
        # STEP 1: Variable Cell Relaxation - optimize lattice with current U parameters
        calcs[j].make_file(('relax','vc-relax'), kpoints=[12,12,12])
        calcs[j].insert_U('relax')
        calcs[j].move_to_calcdir()
        calcs[j].calc('relax')
        calcs[j].xml_extraction()
        calcs[j].celldm_extraction()
        calcs[j].a=calcs[j].a_opt
        
        # STEP 2: Create input files for NSCF and band structure calculations
        calcs[j].make_file(('nscf','nscf'), kpoints=[12,12,12])
        calcs[j].make_file(('points','bands'), kpoints=short_kpath, bands_number_k=short_kper)
        calcs[j].make_file(('long_band','bands'), kpoints=long_kpath, bands_number_k=long_kper)
        for cal in ['nscf','points','long_band']: 
            calcs[j].insert_U(chosen=cal)
            calcs[j].move_to_calcdir(chosen=cal)
    params=[]
    # STEP 3: Execute NSCF and band structure calculations
    for j,calc in enumerate(calcs):
        
        for cal in ['nscf','points']:
            calc.calc(cal)
        calc.xml_extraction() 
        calcs[j].celldm_extraction()
        k_here=calc.k
        occs_then=np.round(np.mean(np.sum(calc.occs,axis=1)),0).astype(int)
        plot_k=np.linalg.norm(k_here,axis=1)
        plot_k[:6]*=-1
        eigs1=calc.eigs  # PBE+U eigenvalues
        eigs2=hse_paths[j][:,3:]  # HSE reference eigenvalues
        index=calc.cbmi
        
        # Create iteration band structure plot for monitoring convergence
        line_labels=['PBE+U','HSE']
        graph_title=str('Bands: i=%s, '%i)
        for key in U[calc.typ].keys():
            graph_title+='$U_{%s} = %s$eV, '%(key,U[calc.typ][key])
        filehandle='%s_i%s'%(calc.typ,i)
        for key in U[calc.typ].keys():
            filehandle+='_U%s-%s'%(key,U[calc.typ][key])
        plot_graph_scatter(plot_k, np.array([eigs1,eigs2]),\
                       graph_title,\
                       filehandle,\
                       eigs_labels=line_labels,\
                       ticks_labels=([plot_k[0], plot_k[6], plot_k[-1]],['L', '$\\Gamma$', 'X']))
    
        
        c=delta_bands(calc.eigs,hse_paths[j][:,3:],index,selection=np.array((1,2)))
        params.append(np.array([calc.bandgap,c,calc.a]))
        # Every 10 iterations, generate high-resolution long band plot
        if i%10==0: 
            print('Generating long band structure plot for iteration', i)
            plot_k-=plot_k[0]
            calc.calc('long_band')
            calc.xml_extraction()
            k_now=calc.k
            
            special_points=np.roll(np.cumsum(long_kper),shift=1);special_points[0]=0
            tick_labels=['L','$\\Gamma$','X','U','K','W']
            eigs1=calc.eigs
            index=calc.cbmi 
            line_labels=['PBE+U','HSE']
            graph_title=str('Long Bands: i=%s, '%i)
            for key in U[calc.typ].keys():
                graph_title+='$U_{%s} = %s$eV, '%(key,np.round(U[calc.typ][key],4))
            filehandle='%s_long_i%s'%(calc.typ,i)
            for key in U[calc.typ].keys():
                filehandle+='_U%s-%s'%(key,np.round(U[calc.typ][key],4))
            filehandle+='.png'
            plot_complex_line(k_now.astype(float), eigs1, graph_title, filehandle, 
                            special_points, ticks=tick_labels)

    
    # ===== OPTIMIZATION STEP =====
    params=np.array(params)
    
    # Register evaluation with Bayesian optimizer
    bayesianOpt.register_param(U_all, params, output_keys)
    bayesianOpt.write_to_csv(csv_filehandle)
    print('Iteration', i, 'Loss:', bayesianOpt.loss_current)
    print(U_all, pbounds)
    
    # Get next point to evaluate based on Gaussian Process
    U_all=bayesianOpt.suggest()
    obj_next=bayesianOpt.loss_current
    
    # ===== CONVERGENCE CHECK =====
    if abs(obj_next - obj) <= threshold:
        print("Optimization has converged!")
        break
    obj=obj_next

# Save optimization results
data=bayesianOpt.data
print('Optimization complete.')



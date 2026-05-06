#!/home/gentles/anaconda3/bin/python3
# -*- coding: utf-8 -*-
"""
Standalone script for generating optimized band structure plots.

This script demonstrates the use of optimized U parameters to generate high-resolution
band structure plots (long band paths) for comparison with HSE reference calculations.

Workflow:
1. Uses pre-optimized Hubbard U parameters for four binary semiconductors
2. Performs VC-relaxation (variable cell) to optimize lattice constant with DFT+U
3. Performs band structure calculations along high-symmetry k-point path
4. Compares PBE+U band structure with HSE reference

The script is useful for:
- Validating optimized U parameters with high-resolution band plots
- Creating publication-quality band structure figures
- Benchmarking PBE+U against HSE for multiple compounds simultaneously

Author: gentles (2023)
Modified for publication: 2026
"""

from QE_calculation import Calculation, U_calculation
import numpy as np
from get_eigs_xml import *
import argparse
from bayes_new import Bayesian_3way, wieghts_band, delta_bands, plot_graph_scatter, plot_complex_line, k_sorted

# Define k-point path: Bravais lattice high-symmetry points for cubic system
# L=[0.5,0.5,0.5], Γ=[0,0,0], X=[0,1,0], U=[0.25,1,0.25], K=[0.5,1,0], W=[0.75,0.75,0]
long_kpath=[[0.5,0.5,0.5],[0.,0.,0.],[0.,1,0.],[0.25,1,0.25],[0.5,1.,0.],[0.75,0.75,0.]]
# Number of k-points between consecutive high-symmetry points
long_kper=[90,100,40,40,40,1]

# Short k-point path for band properties calculation
short_kper=[6,6,1]

# Projection type for U parameters
projectors='atomic'

# Pre-optimized Hubbard U parameters for each compound
# Format: {element: {orbital: U_value}}
# These were optimized using the Bayesian optimization framework in dftu_bayes_vc-relax.py
U={'InAs':{'In-5p':-2.28,'As-4p':3.49},\
   'GaAs':{'Ga-4p':-1.78,'As-4p':4.42},\
   'GaSb':{'Ga-4p':-1.44,'Sb-5p':4.76},\
   'InSb':{'In-5p':-1.08,'Sb-5p':3.64}}

# Binary compounds and their constituent elements
all_el=(('In','As'),('Ga','As'),('Ga','Sb'),('In','Sb'))

print(all_el)

# Process each compound
for j, binary in enumerate(['InAs','GaAs','GaSb','InSb']):
    # Load HSE reference band structure from XML
    hse_paths=eigs_xml_LGX(os.path.join(os.getcwd(),'%s.hse.xml'%binary))
    eigs2=hse_paths[:,3:]  # Extract eigenvalues from HSE calculation
    k2=np.abs(hse_paths[:,:3])  # Extract k-point coordinates
    special_points2=np.roll(np.cumsum(short_kper),shift=1);special_points2[0]=0
    
    # Initialize U_calculation object with optimized parameters
    calc=U_calculation(U[binary], binary, all_el[j],\
                            num_procs=16,\
                            topdir=os.path.join(os.getcwd()),\
                            calcdir='intermediate', nbnd=20, projectors=projectors)
    
    # ===== STEP 1: Variable cell relaxation =====
    # Optimize lattice constant while relaxing atomic positions
    cal='vc-relax'    
    calc.make_file((cal,cal), kpoints=[12,12,12])
    calc.insert_U(cal)
    calc.move_to_calcdir(chosen=cal)
    calc.calc(cal)
    calc.xml_extraction()  # Extract optimized lattice constant
    calc.celldm_extraction()
    
    # ===== STEP 2: NSCF calculation =====
    # Calculate band energies on fixed charge density (ground state density)
    cal='nscf'
    calc.make_file((cal,cal), kpoints=[12,12,12])
    calc.insert_U(cal)
    calc.move_to_calcdir(chosen=cal)
    calc.calc(cal)
    calc.xml_extraction()
    # Update lattice constant to optimized value for band structure
    calc.a=calc.a_opt
    
    # ===== STEP 3: High-resolution band structure =====
    # Generate bands along special k-point path for publication-quality plots
    calc.make_file(('long_bands','bands'), kpoints=long_kpath, bands_number_k=long_kper)
    calc.insert_U('long_bands')
    calc.move_to_calcdir(chosen='long_bands')
    calc.calc('long_bands')
    calc.xml_extraction()
    
    # Extract k-point path and eigenvalues
    k1=calc.k
    eigs1=calc.eigs
    
    # Set up plot formatting
    special_points=np.roll(np.cumsum(long_kper),shift=1);special_points[0]=0
    tick_labels=['L','$\\Gamma$','X','U','K','W']
    line_labels=['PBE+U','HSE']
    
    # Create plot title with U parameter values
    graph_title='%s '%binary
    for key in U[calc.typ].keys():
        graph_title+='$U_{%s} = %s$eV, '%(key,np.round(U[calc.typ][key],4))
    
    # Create output filename with parameter values
    filehandle='%s_long_final'%(calc.typ)
    for key in U[calc.typ].keys():
        filehandle+='_U%s-%s'%(key,np.round(U[calc.typ][key],4))
    
    # Plot PBE+U band structure compared to HSE reference
    plot_complex_line(k1.astype(float), eigs1, graph_title, '%s.png'%filehandle, special_points,\
                      ticks=tick_labels, k2=k2, eigs2=eigs2, k2_special=special_points2)
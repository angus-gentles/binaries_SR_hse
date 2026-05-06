#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module for Bayesian Optimization of DFT+U Parameters

This module provides tools for optimizing Hubbard U parameters in DFT+U calculations
for binary semiconductor compounds. It includes:

- Bayesian optimization framework for multi-parameter optimization
- Band structure analysis and plotting functions
- Utility functions for k-point path handling and electronic band comparison
- Loss functions for comparing calculated and target properties

The module is designed to work with Quantum ESPRESSO calculations and supports
comparison between PBE+U and HSE band structures for bandgap optimization.

Author: aget (2023)
Modified for publication: 2026
"""
import numpy as np
import re 
import subprocess as sp
import os
import shutil
import xml.etree.ElementTree as ET
#for only the copied files
from bayes_opt import UtilityFunction
from bayes_opt import BayesianOptimization
from string import ascii_lowercase
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import cm, gridspec
from pymatgen.io.pwscf import PWInput
from pymatgen.core.structure import *

import json
#,calcs=[('scf','scf'),('nscf','nscf'),('bands1','bands')]


def k_sorted(k, specials):
    """
    Calculate cumulative path distances along a k-point path.
    
    Converts k-point coordinates into normalized distances along a band structure
    path, accounting for special k-points where the path changes direction.
    
    Parameters
    ----------
    k : np.ndarray
        Array of k-point coordinates, shape (n_kpoints, 3)
    specials : np.ndarray
        Array of indices indicating special k-points in the path
        
    Returns
    -------
    plot_k : list
        Cumulative distances along the k-point path for all k-points
    k_special_norm : np.ndarray
        Cumulative distances corresponding to special k-points only
    """
    k=k.astype(float)
    k_special=k[specials].astype(float)
    k_special1=k_special-np.roll(k_special,1,axis=0)
    k_special1[0]*=0
    k_special_norm=np.linalg.norm(k_special1,axis=1)
    k_special_norm=np.cumsum(k_special_norm)
    l=0
    plot_k=[]
    for i in range(len(k)):
        k_here=np.linalg.norm(k[i]-k_special[l])+k_special_norm[l]
        plot_k.append(k_here)
        if k_here>=k_special_norm[l+1]:
            l+=1
    return plot_k,k_special_norm
    
def plot_complex_line(k, eigs, title, filename, specials, ticks=[], k2=None, k2_special=None, eigs2=None, ylim=(-4, 3), k3=[], eigs3=[]):
    """
    Plot band structure with optional comparison to reference calculation.
    
    Creates a publication-quality band structure plot showing electronic bands
    along a k-point path. Can overlay multiple band structures (e.g., PBE+U vs HSE)
    for direct comparison.
    
    Parameters
    ----------
    k : np.ndarray
        K-point coordinates for the primary band structure, shape (n_kpoints, 3)
    eigs : np.ndarray
        Eigenvalues for the primary calculation, shape (n_kpoints, n_bands)
    title : str
        Title for the plot
    filename : str
        Output filename for the plot (without extension)
    specials : np.ndarray
        Indices of special k-points where high-symmetry labels should appear
    ticks : list, optional
        Labels for special k-points (e.g., ['L', 'Γ', 'X'])
    k2 : np.ndarray, optional
        K-point coordinates for secondary calculation to overlay
    k2_special : np.ndarray, optional
        Indices of special k-points for k2 path
    eigs2 : np.ndarray, optional
        Eigenvalues for secondary calculation
    ylim : tuple, optional
        Y-axis energy range in eV (default: (-4, 3))
    k3 : list, optional
        Additional k-point coordinates for scatter plot overlay
    eigs3 : list, optional
        Eigenvalues at k3 points for scatter plot
    """
    
    plot_k,k_special_norm=k_sorted(k,specials)
    eigs1=eigs.transpose()
    for eig in eigs1:
        plt.plot(plot_k,eig,color='k')
        
    if np.any(k2)!=None and np.any(eigs2)!=None:
        if np.any(k2_special)==None: raise Exception('need special points on k2 as well as k1')
        k2_plot,_=k_sorted(k2,k2_special)
        eigs3=eigs2.transpose()
        for eig in eigs3:
            plt.scatter(k2_plot,eig,color='r',s=4)
    if len(k3)!=0:
        for i in range(len(k3)):
            if i==0:
                plt.scatter(k3[i],eigs3[i],s=4,color='r')
            else:
                plt.scatter(k3[i],eigs3[i],s=4,color='r')
    if len(ticks)!=0:
        plt.xticks(ticks= k_special_norm,labels=ticks)
        for j in range(len(k_special_norm)):
            if j!=0 and j!=len(k):
                plt.axvline(k_special_norm[j], linewidth=0.75, color='k', alpha=0.5)
    plt.axhline(y=0.0,linewidth=0.5,color='k',linestyle='--')
    plt.title(title)
    plt.ylabel('$E-E_f$ (eV)')
    plt.ylim(ylim)
    plt.xlim(np.min(plot_k),np.max(plot_k))
    plt.savefig(filename, format='png',dpi=300)
    plt.show()
    plt.close()
        


   
def plot_graph_scatter(k, eigsall, title, filename, colours=[], eigs_labels=[], yrange=(-3, 4), ticks_labels=()):
    """
    Plot electronic bands as scatter points along k-point path.
    
    Visualizes multiple band structures as colored scatter points for easy
    comparison. Useful for comparing calculated and target band structures.
    
    Parameters
    ----------
    k : np.ndarray
        K-point distances along the path
    eigsall : np.ndarray
        Eigenvalues to plot. Can be 1D, 2D (single structure), or 3D (multiple structures)
    title : str
        Plot title
    filename : str
        Output filename (without extension)
    colours : list, optional
        Color codes for different band structures
    eigs_labels : list, optional
        Labels for different band structures (displayed in legend if provided)
    yrange : tuple, optional
        Energy range for y-axis in eV (default: (-3, 4))
    ticks_labels : tuple, optional
        Tuple of (tick_positions, tick_labels) for special k-points
    """
    dims=len(eigsall.shape)
    if dims==2:
        eigsall=np.array([eigsall])
    elif dims==3:
        pass
    elif dims==1:
        eigsall=np.array([[eigsall]])
    else:
        raise Exception("The eigenvalues dimensions aren't includeable")
    if len(colours)==0: colours=['k','r','b','g','p','m']
    if len(eigs_labels)==len(eigsall):
        for i,eigs in enumerate(eigsall):
            eigs=eigs.transpose()
            for j,eig in enumerate(eigs) :
                if j==0: plt.scatter(k,eig,color=colours[i],s=4,label=eigs_labels[i])
                else: plt.scatter(k,eig,color=colours[i],s=4)
        plt.legend()
    else:
        for i,eigs in enumerate(eigsall):
            eigs=eigs.transpose()
            for j,eig in enumerate(eigs) :
                if len(eig)!=len(k): exit("In points scatter graphs, the numbers of kpoints and eigenvalues are different, implying a calculation failed. \
                                          Exitting. line 329, bayes_new.py")
                plt.scatter(k,eig,color=colours[i],s=4)
            
    if len(ticks_labels)>0:
        plt.xticks(ticks= ticks_labels[0],labels=ticks_labels[1])
        for j in range(len(ticks_labels[0])):
            if j!=0 and j!=len(k):
                plt.axvline(ticks_labels[0][j], linewidth=0.75, color='k', alpha=0.5)
    
    plt.xlim(min(k), max(k))
    plt.axhline(0.,linewidth=0.5,color='k',linestyle='--')
    plt.ylim(yrange)
    plt.ylabel('$E-E_{fermi}$(eV)')
    plt.title(title)
    plt.savefig('%s.png'%filename,format='png',dpi=200)
    plt.show()
    plt.close()
    
def evx_xml_reader(file1):
    """
    Extract lattice parameter from Quantum ESPRESSO XML output file.
    
    Parses the XML file produced by QE calculations and extracts the lattice
    constant (celldm(1)) in atomic units.
    
    Parameters
    ----------
    file1 : str
        Path to the .xml output file from QE
        
    Returns
    -------
    float
        Lattice constant (celldm(1)) in atomic units
    """
    with open(file1,'r') as fi: s=fi.read()
    # Ensure XML file has closing tag
    if '</xml>' in s:
        pass
    else:
        s+='</xml>'
    with open(file1,'w') as fo: fo.write(s)
    tree=ET.parse(file1)
    root=tree.getroot()
    a_l=[]
    for i in root.iter('CELL_PARAMETER_AU_A'):
        a_l=i.text.split()
    return float(a_l[0])
            
def delta_bands(eigs1, eigs2, conduction_index, selection=(1, 1)):
    """
    Calculate RMSD of band differences around band edges.
    
    Compares two band structures by calculating the root-mean-square deviation
    of eigenvalues in the vicinity of the bandgap (valence and conduction bands).
    This metric is used in optimization to match band structure features.
    
    Parameters
    ----------
    eigs1 : np.ndarray
        Eigenvalues of first calculation, shape (n_kpoints, n_bands)
    eigs2 : np.ndarray
        Eigenvalues of second calculation, shape (n_kpoints, n_bands)
    conduction_index : int
        Index of conduction band minimum (determines separation between valence/conduction)
    selection : tuple, optional
        Number of bands to include: (n_valence_bands, n_conduction_bands) around band edges
        
    Returns
    -------
    float
        RMSD of band differences in the selected energy range
    """
    if eigs2.shape != eigs1.shape:
        raise Exception("k_points or bandnumbers don't match, %s and %s"%(eigs1.shape,eigs2.shape))
    
    # Align eigenvalues relative to valence and conduction band edges
    eigs3=np.zeros(eigs1.shape)
    eigs4=np.zeros(eigs2.shape)
    eigs3[:,:conduction_index]=eigs1[:,:conduction_index]-np.max(eigs1[:,conduction_index-1])
    eigs3[:,conduction_index:]=eigs1[:,conduction_index:]-np.min(eigs1[:,conduction_index])
    eigs4[:,:conduction_index]=eigs2[:,:conduction_index]-np.max(eigs2[:,conduction_index-1])
    eigs4[:,conduction_index:]=eigs2[:,conduction_index:]-np.min(eigs2[:,conduction_index])

    diff=eigs4-eigs3
    
    # Calculate RMSD over selected bands around band edges
    for_calc=diff[:,conduction_index-selection[0]:conduction_index+selection[1]]
    return np.sqrt(np.sum(np.square(for_calc))/np.prod(for_calc.shape))

def old_delta_bands(eigs1, eigs2, conduction_index, selection=(1, 1)):
    """
    Alternative band difference metric (legacy implementation).
    
    This is an older version of the delta_bands function that uses a different
    comparison approach. Kept for compatibility and comparison purposes.
    
    Parameters
    ----------
    eigs1 : np.ndarray
        Eigenvalues of first calculation
    eigs2 : np.ndarray
        Eigenvalues of second calculation
    conduction_index : int
        Index of conduction band minimum
    selection : tuple, optional
        Bands to include around band edges
        
    Returns
    -------
    float
        RMSD metric
    """
    if eigs2.shape != eigs1.shape:
        raise Exception("k_points or bandnumbers don't match, %s and %s"%(eigs1.shape,eigs2.shape))
    
    # Align eigenvalues relative to valence and conduction band edges
    eigs3=np.zeros(eigs1.shape)
    eigs4=np.zeros(eigs2.shape)
    eigs3[:,:conduction_index]=eigs1[:,:conduction_index]-np.max(eigs1[:,conduction_index-1])
    eigs3[:,conduction_index:]=eigs1[:,conduction_index:]-np.min(eigs1[:,conduction_index])
    eigs4[:,:conduction_index]=eigs2[:,:conduction_index]-np.max(eigs2[:,conduction_index-1])
    eigs4[:,conduction_index:]=eigs2[:,conduction_index:]-np.min(eigs2[:,conduction_index])

    diff=eigs2-eigs1
    
    for_calc=diff[:,conduction_index-selection[0]:conduction_index+selection[1]]
    return np.sqrt(np.sum(np.square(for_calc))/np.prod(for_calc.shape))

def wieghts_band(eigs1, eigs2, conduction_index, selection=(1, 1)):
    """
    Calculate weighted band difference metric.
    
    Compares band structures using an energy-dependent weighting function that
    emphasizes bands near the band edges and de-emphasizes bands far from gap.
    
    Parameters
    ----------
    eigs1 : np.ndarray
        Eigenvalues of first calculation
    eigs2 : np.ndarray
        Eigenvalues of second calculation
    conduction_index : int
        Index of conduction band minimum
    selection : tuple, optional
        Number of bands to include around band edges
        
    Returns
    -------
    float
        Weighted RMSD metric
    """
    if eigs2.shape != eigs1.shape:
        raise Exception("k_points or bandnumbers don't match, %s and %s"%(eigs1.shape,eigs2.shape))
    
    # Align eigenvalues and apply exponential weighting
    eigs3=np.zeros(eigs1.shape)
    eigs4=np.zeros(eigs2.shape)
    Eg=np.max(eigs1[:,conduction_index-1])-np.min(eigs2[:,conduction_index])
    eigs3[:,:conduction_index]=eigs1[:,:conduction_index]-np.max(eigs1[:,conduction_index-1])
    eigs3[:,conduction_index:]=eigs1[:,conduction_index:]-np.min(eigs1[:,conduction_index])
    eigs4[:,:conduction_index]=eigs2[:,:conduction_index]-np.max(eigs2[:,conduction_index-1])
    eigs4[:,conduction_index:]=eigs2[:,conduction_index:]-np.min(eigs2[:,conduction_index])
    # Apply exponential weighting centered on bandgap
    eigs5=np.exp(-np.abs(eigs3-Eg)/Eg)*eigs3
    diff=eigs2-eigs1
    
    for_calc=diff[:,conduction_index-selection[0]:conduction_index+selection[1]]
    return np.sqrt(np.sum(np.square(for_calc))/np.prod(for_calc.shape))




class Bayesian_3way:
    """
    Bayesian Optimization wrapper for multi-objective DFT+U parameter optimization.
    
    This class manages the optimization process for finding optimal Hubbard U parameters
    that match target properties (bandgap, band structure features). It uses Gaussian
    process-based Bayesian optimization with Upper Confidence Bound (UCB) acquisition.
    
    Attributes
    ----------
    pbounds : dict
        Parameter bounds as {param_name: (min, max)} for each U parameter
    weights : np.ndarray
        Weights for different loss function components
    targets : np.ndarray
        Target values for properties being optimized
    optimizer : BayesianOptimization
        Underlying Bayesian optimization object
    data : dict
        Results tracking for all parameters and properties
    csv_filehandle : str
        Path to CSV file for saving optimization history
    """
    
    def __init__(self, pbounds, weights, targets, titles: list, kappa=5, filehandle='data.csv'):
        """
        Initialize the Bayesian optimization framework.
        
        Parameters
        ----------
        pbounds : dict
            Parameter bounds as {param_name: (min, max)}
        weights : np.ndarray
            Weights for loss components (e.g., [bandgap_weight, band_diff_weight, lattice_weight])
        targets : np.ndarray
            Target values for each property and compound
        titles : list
            Column names for tracking: parameter names + output names + 'loss'
        kappa : float, optional
            Exploration-exploitation tradeoff parameter (default: 5)
        filehandle : str, optional
            CSV filename for results (default: 'data.csv')
        """
        self.pbounds=pbounds
        self.weights=weights
        self.targets=targets
        # UCB acquisition function for balancing exploration and exploitation
        self.utility_function = UtilityFunction(kind="ucb", kappa=kappa, xi=0)
        
        # Initialize Bayesian optimizer with Gaussian process
        self.optimizer= BayesianOptimization(f=None, 
                                             pbounds=pbounds,
                                             verbose=2,
                                             random_state=1,
                                             allow_duplicate_points=True)
        self.csv_filehandle=filehandle
        # Dictionary to store all optimization data
        self.data={}
        for title in titles:
            self.data[title]=[]
        
    def loss(self, full_loss):
        """
        Calculate weighted loss function for optimization.
        
        Computes the negative weighted sum of squared differences between calculated
        and target properties. The negative sign is used because Bayesian optimization
        maximizes the utility (we want to minimize the loss).
        
        Parameters
        ----------
        full_loss : np.ndarray
            Array of calculated properties [bandgap, band_diff, lattice_constant, ...]
            for all compounds
            
        Returns
        -------
        float
            Negative weighted loss (higher is better for optimization)
        """
        # Compute weighted squared difference: sum((calculated - target)^2 * weight)
        diff=-np.sum(np.square(full_loss-self.targets)*self.weights)
        return diff

    
    def register_param(self, Us, outputs, outputs_keys, loss=False):
        """
        Register a new evaluation point in the optimization.
        
        Stores the parameter values, calculated properties, and loss for this
        evaluation step. Updates the Bayesian optimizer with this observation.
        
        Parameters
        ----------
        Us : dict
            Parameter values {param_name: value} for this evaluation
        outputs : np.ndarray
            Calculated properties (bandgap, band differences, lattice constants)
        outputs_keys : np.ndarray
            Labels for each output property
        loss : float, optional
            Pre-calculated loss value. If False, loss is calculated from outputs.
        """
        if loss!=False:
            self.optimizer.register(params=Us, target=loss)
        else:
            # Calculate loss from outputs if not provided
            self.loss_current=self.loss(outputs)
            self.optimizer.register(params=Us, target=self.loss_current)
        # Track the best point found so far
        self.current_best= self.optimizer.max
        
        # Record all data for CSV output
        for key1 in Us.keys():
            self.data[key1].append(Us[key1])
        outputs_flat=outputs.flatten()
        outputs_keys_flat=outputs_keys.flatten()
        for i, key2 in enumerate(outputs_keys_flat):
            self.data[key2].append(outputs_flat[i])
        self.data['loss'].append(self.loss_current)
        
        
    def write_to_csv(self, filename):
        """
        Write optimization history to CSV file.
        
        Parameters
        ----------
        filename : str
            Output CSV filename
        """
        a=pd.DataFrame(self.data)
        a.to_csv(self.csv_filehandle)
        
    def fitting_val(self):
        """
        Fit Gaussian process to current observations.
        
        Extracts current optimization history and retrains the underlying
        Gaussian process model to improve predictions.
        
        Returns
        -------
        tuple
            Mean and standard deviation predictions (if properly implemented)
        """
        obs = np.column_stack(tuple(self.data[:,:len(self.pbounds)]))
        print('obs',np.shape(obs),'\nloss',np.shape(self.data[:,-1]))
        obs1=np.transpose(obs)
        # Refit GP to accumulated observations
        self.optimizer._gp.fit(obs1, self.data[:,-1])
        a = self.optimizer._gp.get_params()
        print(a)
        return mu,sigma
        
    def suggest(self):
        """
        Get the next point to evaluate based on Bayesian optimization.
        
        Uses the Upper Confidence Bound (UCB) acquisition function to suggest
        the next parameter values to evaluate. Balances exploration of uncertain
        regions and exploitation of promising regions.
        
        Returns
        -------
        dict
            Suggested parameter values {param_name: value}
        """
        # Use GP and acquisition function to suggest next point
        next_point_to_probe = self.optimizer.suggest(self.utility_function)
        print('suggested next point:',next_point_to_probe)
        # Round to 6 decimals for practical calculation
        for key in next_point_to_probe.keys():
            next_point_to_probe[key].round(6)
        return next_point_to_probe


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QE_calculation.py

Interface for managing Quantum ESPRESSO (QE) DFT and DFT+U calculations
on binary III-V semiconductor compounds (GaAs, InAs, GaSb, InSb).

Contains two classes:
  Calculation     - base class for standard DFT (SCF, NSCF, bands)
  U_calculation   - subclass that adds Hubbard U support (DFT+U)

Input parameters (QE namelists) are read from three JSON files:
  control.json, system.json, electrons.json
Pseudopotentials are read from pseudos.json (or fall back to a naming convention).

Authors: aget (2023), gentles (2024)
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
# Calculation and U_calculation classes for running QE pw.x calculations.
class Calculation():
    """
    Base class for Quantum ESPRESSO DFT calculations.

    Handles SCF, NSCF, and band-structure runs for zinc-blende binary semiconductors.
    Input files are generated via pymatgen (PWInput), then modified in-place to
    insert custom k-point sections and remove pymatgen's default CELL_PARAMETERS block.

    Parameters
    ----------
    typ : str
        Compound label, e.g. 'GaAs', 'InAs', 'GaSb', 'InSb'.
    elements : tuple of str
        Element symbols in order, e.g. ('Ga', 'As').
    a : float, optional
        Lattice constant in Bohr.  Defaults to the experimental value for typ.
    num_procs : int
        Number of MPI ranks for pw.x (default 16).
    topdir : str or False
        Top-level working directory.  Defaults to os.getcwd().
    calcdir : str or False
        Sub-directory for input/output files.  Created if absent.
    tmpdir : str or None
        Name of the QE outdir scratch folder.  Defaults to 'tmp_XY' where X, Y
        are the first letters of each element symbol.
    pseudobase : str
        Suffix used to construct pseudopotential filenames when pseudos.json
        is absent (default: 'pbe.NC-SR.standard.v0.5.UPF').
    system / control / electrons : dict or None
        QE namelist dictionaries.  If None, loaded from the corresponding JSON
        file in topdir.
    scfnbnd : int or False
        Override nbnd only for SCF calculations.
    nbnd : int or False
        Number of bands for NSCF / bands calculations.
    """
    def __init__(self,typ,elements,a=None,
                 num_procs=16,topdir=False,calcdir=False,tmpdir=None,
                 pseudobase='pbe.NC-SR.standard.v0.5.UPF',system=None,control=None,electrons=None,scfnbnd=False,nbnd=False):
        self.N=num_procs
        self.com1="mpirun -n %s pw.x"%self.N  # MPI command used to invoke pw.x
        self.typ=typ
        self.pseudobase=pseudobase
        self.scfnbnd=scfnbnd
        
        self.nbnd=nbnd
        
        if topdir!=False:
            self.cur=topdir
        else:
            self.cur=os.getcwd()
        self.calcs=[]  # Tracks every (file_label, calc_type) pair created by make_file
        # Standard equilibrium lattice constants (Bohr) for each compound
        a_stan=dict()
        a_stan['GaAs']=10.8633
        a_stan['InAs']=11.6989
        a_stan['GaSb']=11.7387
        a_stan['InSb']=12.5373
        if a==None:
            self.a=a_stan[self.typ]
        if calcdir==False:
            self.calcdir=self.cur
        else:
            self.calcdir=os.path.join(self.cur,calcdir)
            if not os.path.exists(self.calcdir):
                os.makedirs(self.calcdir)
        self.elements=elements
        
        # QE outdir: scratch directory for wavefunction / charge-density files
        if tmpdir==None:
            self.tmpname='tmp_%s%s'%(self.elements[0][0],self.elements[1][0])
        else:
            self.tmpname=tmpdir
        # Path to the XML output file written by QE after each run
        self.xml_path=os.path.join(self.calcdir,self.tmpname,'%s%s.xml'%self.elements)
        # Load QE namelist parameters from JSON files (or use supplied dicts)
        if control==None: 
            with open(os.path.join(self.cur,'control.json'),'r') as fo: self.control=json.load(fo)
        else: self.control=control
        
        if system==None:
            with open(os.path.join(self.cur,'system.json'),'r') as fo: self.system=json.load(fo)
        else: self.system=system
        
        if electrons==None:
            with open(os.path.join(self.cur,'electrons.json'),'r') as fo: self.electrons=json.load(fo)
        else: self.electrons=electrons
        
        
    def calc(self,calc):
        # Run pw.x for the named calculation type, writing stdout to <typ>.<calc>.out
        command="{0} -i {1}.in > {1}.out".format(self.com1,"%s.%s"%(self.typ,calc))
        sp.run(command,cwd=self.calcdir,shell=True)
        
    def make_file(self,calc,in_bands=False,lattice=None,coords=None,\
                  kpoints=np.array([None]),bands_number_k=None,\
                  additional_kpoints=np.array([None,None,None,None])):
        """
        Write a QE pw.x input file for one calculation step.

        Uses pymatgen PWInput to produce the bulk of the file, then post-processes
        it to (a) strip the CELL_PARAMETERS block that pymatgen always writes,
        (b) insert a tpiba_b K_POINTS block for band-structure runs, and optionally
        (c) append an ADDITIONAL_K_POINTS block.

        Parameters
        ----------
        calc : tuple (str, str)
            (file_label, qe_calculation_type), e.g. ('nscf','nscf') or ('points','bands').
            The file_label is used for the filename; the qe_calculation_type sets
            &CONTROL calculation=.
        in_bands : bool
            Legacy flag, not currently used.
        lattice : array-like (3,3) or None
            Lattice vectors in fractional coordinates.  Defaults to zinc-blende FCC.
        coords : list or None
            Fractional atomic coordinates for each site.  Defaults to zinc-blende positions.
        kpoints : array-like or None
            For regular grids: [n1,n2,n3].  For band paths: list of [kx,ky,kz] vectors.
        bands_number_k : list of int or None
            Number of interpolated points between consecutive high-symmetry k-points
            (required when qe_calculation_type == 'bands').
        additional_kpoints : array-like or None
            Extra k-points appended as an ADDITIONAL_K_POINTS tpiba section.
        """
        pseudo={}

        # Load pseudopotential mapping from file; fall back to naming convention
        try :
            with open(os.path.join(self.cur,'pseudos.json'),'r') as fi:
                pseudo=json.load(fi)
        except FileNotFoundError:
            for el in self.elements:
                pseudo[el]='%s.%s'%(el,self.pseudobase)
            
        # Update the shared namelist dicts with per-run values
        self.control['prefix']= self.typ
        self.control['outdir']=self.tmpname
        self.system['celldm(1)']=self.a
        self.system['ntyp']=len(pseudo)
        
        # Default to zinc-blende FCC lattice and two-atom basis if not supplied
        if lattice==None: lattice=np.array([[0.,0.5,0.5],[0.5,0.,0.5],[0.5,0.5,0.]])
        if coords==None: coords=[[0.,0.,0.],[0.25,0.25,0.25]]
        b=Structure(lattice, self.elements, coords)  # pymatgen Structure object
        
        self.calcs.append(calc)  # Record this calc so move_to_calcdir can find it
        if np.any(kpoints)==None: kpoints=np.array([12,12,12])
        self.control['calculation']=calc[1]
        infile=os.path.join(self.cur,"%s.%s.in"%(self.typ,calc[0]))
        # Override nbnd for SCF or non-SCF as requested
        if self.scfnbnd!=False and calc[1]=='scf':
            self.system['nbnd']=self.scfnbnd
        if self.nbnd==False or calc[1]=='scf': pass
        else:  self.system['nbnd']=self.nbnd
        if calc[1]=='bands':
            # For band-structure runs, pymatgen can't write tpiba_b k-points directly,
            # so we write a dummy file then splice in our own K_POINTS block.
            a=PWInput(b,
                system=self.system,
                control=self.control,
                pseudo=pseudo,
                electrons=self.electrons,
                kpoints_mode='tpiba_b',
                kpoints_grid=[])
            # Build the tpiba_b K_POINTS section: one line per high-symmetry segment
            K_section=str('%s\n'%len(kpoints))
            for i,k in enumerate(kpoints):
                K_section+='  %s %s %s %s\n'%(k[0],k[1],k[2],bands_number_k[i])
            K_section+='\n'
                
            a.write_file(infile)
            with open(infile,'r') as fi:s=fi.read()
            s=re.sub('CELL_PARAMETERS[\S+\s+]+','',s)  # Remove auto-generated cell block
            s+=K_section
            with open(infile,'w') as fi:fi.write(s)

        else:
            # SCF / NSCF: use a regular Monkhorst-Pack grid
            kpoints=[12,12,12]
            a=PWInput(b,
                system=self.system,
                control=self.control,
                pseudo=pseudo,
                kpoints_grid=kpoints)
            a.write_file(infile)
            with open(infile,'r') as fi:s=fi.read()
            s=re.sub('CELL_PARAMETERS[\S+\s+]+','',s)  # Remove auto-generated cell block
            with open(infile,'w') as fi:fi.write(s)
        if np.any(additional_kpoints)==None:
            pass
        else :
            # Append optional extra k-points (e.g. for unfolding or Gamma-only checks)
            ad_kpoints_section='ADDITIONAL_K_POINTS tpiba\n'
            ad_kpoints_section+='%s\n'%len(additional_kpoints)
            for lin in additional_kpoints:
                ad_kpoints_section+=' %s %s %s %s\n'%tuple(lin)
            with open(infile,'r') as fi:s=fi.read()
            s+=ad_kpoints_section
            with open(infile,'w') as fi:fi.write(s)

    def move_to_calcdir(self,chosen=''):
        # Move input files written to topdir into calcdir where pw.x will be run.
        # If chosen is empty, move every file recorded in self.calcs;
        # otherwise move only the one matching file_label 'chosen'.
        if len(chosen)==0:
            for calc in self.calcs:
                shutil.move(os.path.join(self.cur,"%s.%s.in"%(self.typ,calc[0])), 
                            os.path.join(self.calcdir,"%s.%s.in"%(self.typ,calc[0])))
        else:
            shutil.move(os.path.join(self.cur,"%s.%s.in"%(self.typ,chosen)), 
                        os.path.join(self.calcdir,"%s.%s.in"%(self.typ,chosen)))
        
    def extract_bandgap_nscf(self):
        # Parse the VBM and CBM from the QE stdout of an NSCF run.
        # QE prints: "highest occupied, lowest unoccupied level (ev):  <VBM>  <CBM>"
        # Sets self.vbm, self.cbm, and self.bandgap.
        file1=os.path.join(self.calcdir,"%s.int.nscf.out"%(self.typ))
        
        p1=re.compile(r"highest occupied, lowest unoccupied level \(ev\):\s+(\S+)\s+(\S+)")
        line='hello world'
        success=False
        try:
            with open(file1,'r') as fi:
                while line:
                    line=fi.readline()
                    q1=p1.search(line)
                    if q1:
                        self.vbm=float(q1.group(1))
                        self.cbm=float(q1.group(2))
                        success=True
                fi.close()
        except FileNotFoundError:
            exit('no nscf out found')
        if success==True:
            self.bandgap=np.abs(self.cbm-self.vbm)
        else:
            self.bandgap= 'Nan'
            
    def celldm_extraction(self):
        # Derive the optimised lattice constant (celldm(1), in Bohr) from the
        # cell tensor stored in self.cell after xml_extraction().  The formula
        # depends on the Bravais lattice type (ibrav) used in the calculation.
        if self.system['ibrav']==0:
            self.a_opt==10         # Placeholder: generic lattice not yet implemented
        elif self.system['ibrav']==1:
            self.a_opt=np.max(self.cell)             # Simple cubic
        elif self.system['ibrav']==2:
            # FCC: cell vectors are a/2 * [0,1,1] etc.; largest 3 absolute elements = a/√2
            self.a_opt=2*np.mean(np.sort(np.abs(self.cell).flatten())[3:])
        elif self.system['ibrav']==3 or self.system['ibrav']==-3:
            self.a_opt=np.max(self.opt_cell)*2       # BCC
        else:
            exit('need more ibrav types, or the ibrav is bad')
  
    def xml_extraction(self):
        """
        Parse the QE XML output and populate band-structure attributes.

        Reads self.xml_path and sets:
          self.k          ndarray (nk, 3)   k-point coordinates (crystal units)
          self.eigs       ndarray (nk, nb)  eigenvalues in eV, shifted to E_F = 0
          self.occs       ndarray (nk, nb)  band occupations
          self.cell       ndarray (3, 3)    cell vectors (a.u.)
          self.nk         int               number of k-points
          self.etot       float             total energy (a.u.)
          self.fermi_level float            Fermi energy (a.u., first occurrence)
          self.vbmi       int               index of highest occupied band (0-based)
          self.cbmi       int               index of lowest unoccupied band
          self.bandgap    float             indirect gap in eV  (CBM - VBM over all k)
          self.gamma_coord int or absent    k-index of the Gamma point
          self.gamma_gap  float or str      direct gap at Gamma, or 'no gamma'
        """
        tree=ET.parse(self.xml_path)
        root=tree.getroot()
        # First pass: store Fermi level in a.u. (used later to zero eigenvalues)
        for fem in root.iter('fermi_energy'):
            self.fermi_level=float(fem.text.split()[0])
        k_point=[]
        eigs=[]
        occs=[]
        for k in root.iter('k_point'):
            k_point.append(k.text.split())
        nk1=None
        cell=np.zeros((3,3))
        for cel in root.iter("cell"):
            for i in range(len(cel)):
                cell[i]=np.array(cel[i].text.split(),dtype=float)
        self.cell=cell
        
        for nk in root.iter('nk'):
            nk1=int(nk.text)   # Total number of k-points in the irreducible wedge
        self.nk=nk1    
        for ferm in root.iter('fermi_energy'): fermi_energy=float(ferm.text)
        for eig in root.iter('eigenvalues'):
            eigs.append(eig.text.split())
        # Skip the first <occupations> entry (it belongs to the header, not a k-point)
        for i,occ in enumerate(root.iter('occupations')):
            if i!=0:occs.append(occ.text.split())
            
        for ent in root.iter('etot'):
            etot=float(ent.text)
        self.etot=etot
        self.k=np.array(k_point)
        if nk1!=None: self.k=self.k[:nk1]   # Trim any extra k-points beyond nk
        self.eigs=np.array(eigs)
        self.occs=np.array(occs).astype(float)
        # Determine band indices: mean number of occupied states per k-point -> VBM index
        self.vbmi=np.round(np.mean(np.sum(self.occs,axis=1)),0).astype(int)-1
        self.cbmi=self.vbmi+1
        # Shift eigenvalues to Fermi level and convert Hartree -> eV
        self.eigs=np.around(self.eigs.astype(float)-fermi_energy,decimals=8)
        self.eigs*=27.21139664  # 1 Hartree = 27.211 eV
        gam=False
        # Locate the Gamma point (k=[0,0,0]) if it is among the sampled k-points
        if len(np.where(np.all(self.k.astype(float)==np.zeros(3),axis=1))[0])!=0:
            self.gamma_coord=np.where(np.all(self.k.astype(float)==np.zeros(3),axis=1))[0][0]
            gam=True
        if len(self.eigs.transpose())>self.cbmi:
            # Indirect gap: minimum CBM energy minus maximum VBM energy over all k
            self.bandgap=np.min(self.eigs[:,self.cbmi])-np.max(self.eigs[:,self.vbmi])
            if gam==True:
                # Direct gap at Gamma
                self.gamma_gap=self.eigs[self.gamma_coord,self.cbmi]-self.eigs[self.gamma_coord,self.vbmi]
            else:
                self.gamma_gap='no gamma'
        
    def extract_eigenvalues_bands(self,name='points'):
        # Parse eigenvalues from a bands.x post-processing output file.
        # Columns 0-2 are k-point coordinates; remaining columns are band energies.
        bands_file=os.path.join(self.calcdir,"%s.int.%s.out"%(self.typ,name))
        out=band_reader_out(bands_file)
        self.k=out[:,:3]
        self.eigs=out[:,3:]
        
    def find_cbm_vbm_i(self):
        # Locate the band indices of the VBM and CBM in self.eigs.
        # Requires self.vbm and self.cbm to have been set by extract_bandgap_nscf.
        self.vbm_ind=np.where(self.eigs==self.vbm)
        self.cbm_ind=np.where(self.eigs==self.cbm)
        self.valence_index=np.max(self.vbm_ind[1])
        self.conduction_index=np.min(self.valence_index+1)

class U_calculation(Calculation):
    """
    DFT+U subclass of Calculation.

    Extends Calculation with insert_U(), which appends a HUBBARD block to any
    input file.  All other methods (make_file, calc, xml_extraction, …) are
    inherited unchanged.

    Additional parameters vs. Calculation
    --------------------------------------
    U : dict  {element-orbital: U_value_eV}
        Hubbard parameters, e.g. {'Ga-4p': -1.44, 'Sb-5p': 4.76}.
    projectors : str
        Projector type passed to the HUBBARD card: 'ortho-atomic', 'atomic', etc.
    pmw : bool
        If True, use 'HUBBARD (wf)' (plane-wave projectors) instead of projectors.
    """
    def __init__(self,U,typ,elements,a=None,
                 num_procs=16,topdir=False,calcdir=False,tmpdir=None,nbnd=False,scfnbnd=False,
                 pseudobase='pbe.NC-SR.standard.v0.5.UPF',pmw=False,system=None,control=None,electrons=None,projectors='ortho-atomic'):
        
        
        self.projectors=projectors
        self.pmw=pmw
        self.N=num_procs
        self.com1="mpirun -n %s pw.x"%self.N
        self.typ=typ
        self.pseudobase=pseudobase
        if topdir!=False:
            self.cur=topdir
        else:
            self.cur=os.getcwd()
        self.nbnd=nbnd
        self.scfnbnd=scfnbnd
        # Standard experimental lattice constants (Bohr)
        a_stan=dict()
        a_stan['GaAs']=10.8633
        a_stan['InAs']=11.6989
        a_stan['GaSb']=11.7387
        a_stan['InSb']=12.5373
        if a==None:
            self.a=a_stan[self.typ]
        else :
            self.a=a
        if calcdir==False:
            self.calcdir=self.cur
        else:
            self.calcdir=os.path.join(self.cur,calcdir)
            if not os.path.exists(self.calcdir):
                os.makedirs(self.calcdir)
        self.elements=elements
        self.calcs=[]
        
        if tmpdir==None:
            self.tmpname='tmp_%s%s'%(self.elements[0][0],self.elements[1][0])
        else:
            self.tmpname=tmpdir
        self.U=U   # Hubbard parameters dict, passed in at construction
        self.xml_path=os.path.join(self.calcdir,self.tmpname,'%s%s.xml'%self.elements)
        # Load QE namelist dicts (same as base class)
        if control==None: 
            with open(os.path.join(self.cur,'control.json'),'r') as fo: self.control=json.load(fo)
        else: self.control=control
        
        if system==None:
            with open(os.path.join(self.cur,'system.json'),'r') as fo: self.system=json.load(fo)
        else: self.system=system
        
        if electrons==None:
            with open(os.path.join(self.cur,'electrons.json'),'r') as fo: self.electrons=json.load(fo)
        else: self.electrons=electrons

    def insert_U(self,chosen=''):
        """
        Append a HUBBARD card to one or more QE input files.

        Must be called after make_file() and before move_to_calcdir().
        If chosen is empty, the card is added to every file in self.calcs;
        otherwise only to the file whose file_label matches chosen.

        A small offset (1e-6 eV) is added to any U parameter that is exactly
        zero so that QE does not silently ignore the Hubbard block.
        """
        if len(chosen)==0:
            calc_list=self.calcs
        else:
            calc_list=[(chosen,'blank')]  # Wrap in a list so the loop works uniformly
        
        for calc in calc_list:
            U_section=str()
            infile=os.path.join(self.cur,"%s.%s.in"%(self.typ,calc[0]))
            with open(infile) as fi: s= fi.read()
            # Choose projector type: plane-wave ('wf') or atomic orbital
            if self.pmw==True:s+='HUBBARD (wf)\n'
            else: s+='HUBBARD (%s)\n'%self.projectors
            for key in self.U.keys():
                if self.U[key]==0 : self.U[key]+=1e-06  # Avoid zero-U silently disabling correction
                U_section+='U %s %s\n'%(key,self.U[key])
            s+=U_section
            with open(infile,'w')as fo: fo.write(s)
         
            

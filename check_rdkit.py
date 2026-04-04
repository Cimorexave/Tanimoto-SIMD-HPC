#!/usr/bin/env python3
"""Check if RDKit is available and what datasets it provides."""
import sys

try:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import DataStructs
    print("RDKit is available")
    print(f"RDKit version: {rdkit.__version__}")
    
    # Check what's available in rdkit.Chem
    print("\nAvailable in rdkit.Chem:")
    print(dir(Chem)[:20])
    
    # Check for dataset utilities
    try:
        from rdkit.Chem import rdMolDescriptors
        print("\nrdMolDescriptors available")
    except ImportError:
        print("\nrdMolDescriptors not available")
        
except ImportError as e:
    print(f"RDKit not installed: {e}")
    print("\nTo install RDKit for benchmarking:")
    print("pip install rdkit-pypi")
    
# Check for other cheminformatics libraries
print("\n" + "="*60)
print("Checking for other cheminformatics libraries:")

try:
    import openeye
    print("OpenEye toolkit available")
except ImportError:
    print("OpenEye toolkit not installed")

try:
    import deepchem
    print("DeepChem available")
except ImportError:
    print("DeepChem not installed")

try:
    import chembl_webresource_client
    print("ChEMBL webresource client available")
except ImportError:
    print("ChEMBL webresource client not installed")
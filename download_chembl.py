#!/usr/bin/env python3
"""
Download and prepare ChEMBL dataset for fingerprint benchmarking.
This script downloads a subset of ChEMBL, generates Morgan fingerprints,
and saves them as binary NumPy arrays for efficient benchmarking.
"""
import os
import sys
import time
import gzip
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Try to import RDKit
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import DataStructs
    from rdkit.Chem import rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("WARNING: RDKit not available. Will download dataset but cannot generate fingerprints.")
    print("Install RDKit with: pip install rdkit-pypi")

# Configuration
DATA_DIR = Path("data")
CHEMBL_URL = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_33_chemreps.txt.gz"
SAMPLE_SIZE = 100000  # Number of molecules to sample for benchmarking
FINGERPRINT_SIZES = [1024, 2048]  # Bit sizes to generate

def download_chembl_dataset():
    """Download ChEMBL dataset."""
    DATA_DIR.mkdir(exist_ok=True)
    
    output_path = DATA_DIR / "chembl_33_chemreps.txt.gz"
    extracted_path = DATA_DIR / "chembl_33_chemreps.txt"
    
    # Check if already downloaded
    if extracted_path.exists():
        print(f"Dataset already exists at {extracted_path}")
        return extracted_path
    
    print(f"Downloading ChEMBL dataset from {CHEMBL_URL}")
    print(f"This may take a while (file is ~1.5 GB)...")
    
    try:
        # Download with progress bar
        response = requests.get(CHEMBL_URL, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        with open(output_path, 'wb') as f, tqdm(
            desc="Downloading",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024
        ) as pbar:
            for data in response.iter_content(block_size):
                f.write(data)
                pbar.update(len(data))
        
        print(f"Download complete: {output_path}")
        
        # Extract the gzipped file
        print("Extracting dataset...")
        with gzip.open(output_path, 'rb') as f_in:
            with open(extracted_path, 'wb') as f_out:
                # Read in chunks to handle large file
                chunk_size = 8192
                while True:
                    chunk = f_in.read(chunk_size)
                    if not chunk:
                        break
                    f_out.write(chunk)
        
        print(f"Extraction complete: {extracted_path}")
        
        # Remove the gzipped file to save space
        os.remove(output_path)
        
        return extracted_path
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Try alternative: use a smaller pre-sampled dataset
        return create_sample_dataset()

def create_sample_dataset():
    """Create a sample dataset if download fails."""
    print("Creating sample dataset with random SMILES...")
    
    # Generate some sample SMILES
    sample_smiles = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "C1=CC=C(C=C1)C=O",  # Benzaldehyde
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
        "CN(C)CCCN1C2=CC=CC=C2SC3=C1C=C(C=C3)Cl",  # Chlorpromazine
        "CC(C)C1=CC(=C(C(=C1)O)C)C",  # Thymol
        "C1=CC=C(C=C1)CC(C(=O)O)N",  # Phenylalanine
        "C1CCCCC1",  # Cyclohexane
        "CCO",  # Ethanol
        "CCN(CC)CC",  # Triethylamine
    ]
    
    # Repeat to get more samples
    all_smiles = sample_smiles * (SAMPLE_SIZE // len(sample_smiles) + 1)
    all_smiles = all_smiles[:SAMPLE_SIZE]
    
    # Save to file
    output_path = DATA_DIR / "sample_smiles.txt"
    with open(output_path, 'w') as f:
        f.write("smiles\n")
        for smiles in all_smiles:
            f.write(f"{smiles}\n")
    
    print(f"Created sample dataset with {len(all_smiles)} molecules at {output_path}")
    return output_path

def load_smiles_from_file(file_path):
    """Load SMILES from ChEMBL file."""
    print(f"Loading SMILES from {file_path}")
    
    try:
        # ChEMBL file is tab-separated with many columns
        # The SMILES column is usually named 'canonical_smiles' or 'smiles'
        df = pd.read_csv(file_path, sep='\t', low_memory=False)
        
        # Try to find SMILES column
        smiles_columns = ['canonical_smiles', 'smiles', 'SMILES', 'Canonical_Smiles']
        smiles_col = None
        for col in smiles_columns:
            if col in df.columns:
                smiles_col = col
                break
        
        if smiles_col is None:
            # Try to find any column containing 'smiles' (case-insensitive)
            for col in df.columns:
                if 'smiles' in col.lower():
                    smiles_col = col
                    break
        
        if smiles_col is None:
            print("Could not find SMILES column. Using first column as SMILES.")
            smiles_col = df.columns[0]
        
        print(f"Using column '{smiles_col}' for SMILES")
        
        # Get SMILES and remove NaN values
        smiles_list = df[smiles_col].dropna().astype(str).tolist()
        
        # Remove duplicates
        smiles_list = list(set(smiles_list))
        
        print(f"Loaded {len(smiles_list)} unique SMILES")
        
        # Sample if we have too many
        if len(smiles_list) > SAMPLE_SIZE:
            print(f"Sampling {SAMPLE_SIZE} molecules from {len(smiles_list)} total")
            smiles_list = np.random.choice(smiles_list, SAMPLE_SIZE, replace=False).tolist()
        
        return smiles_list
        
    except Exception as e:
        print(f"Error loading ChEMBL file: {e}")
        print("Trying alternative loading method...")
        
        # Try simpler approach: read line by line
        smiles_list = []
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            # Skip header
            header = f.readline()
            
            for line in tqdm(f, desc="Reading file"):
                parts = line.strip().split('\t')
                if len(parts) > 0:
                    smiles = parts[0].strip()
                    if smiles and smiles != 'smiles' and smiles != 'canonical_smiles':
                        smiles_list.append(smiles)
        
        # Remove duplicates and sample
        smiles_list = list(set(smiles_list))
        if len(smiles_list) > SAMPLE_SIZE:
            smiles_list = np.random.choice(smiles_list, SAMPLE_SIZE, replace=False).tolist()
        
        print(f"Loaded {len(smiles_list)} SMILES")
        return smiles_list

def generate_fingerprints(smiles_list, fp_size=1024):
    """Generate Morgan fingerprints from SMILES list."""
    if not RDKIT_AVAILABLE:
        print("ERROR: RDKit not available. Cannot generate fingerprints.")
        return None
    
    print(f"Generating {fp_size}-bit Morgan fingerprints for {len(smiles_list)} molecules...")
    
    fingerprints = []
    valid_smiles = []
    failed_count = 0
    
    for smiles in tqdm(smiles_list, desc=f"Generating {fp_size}-bit FPs"):
        try:
            # Parse SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                failed_count += 1
                continue
            
            # Generate Morgan fingerprint (radius=2, similar to ECFP4)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=fp_size)
            
            # Convert to numpy array
            arr = np.zeros((1,), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            
            fingerprints.append(arr)
            valid_smiles.append(smiles)
            
        except Exception as e:
            failed_count += 1
            continue
    
    print(f"Successfully generated fingerprints for {len(fingerprints)} molecules")
    print(f"Failed to process {failed_count} molecules")
    
    if len(fingerprints) == 0:
        print("ERROR: No fingerprints generated!")
        return None
    
    # Convert to numpy array
    fp_array = np.vstack(fingerprints)
    print(f"Fingerprint array shape: {fp_array.shape}")
    
    return fp_array, valid_smiles

def save_fingerprints(fingerprints, smiles, fp_size):
    """Save fingerprints and SMILES to disk."""
    fp_path = DATA_DIR / f"chembl_fingerprints_{fp_size}bit.npy"
    smiles_path = DATA_DIR / f"chembl_smiles_{fp_size}bit.txt"
    
    # Save fingerprints
    np.save(fp_path, fingerprints)
    print(f"Saved fingerprints to {fp_path}")
    
    # Save SMILES
    with open(smiles_path, 'w') as f:
        for s in smiles:
            f.write(f"{s}\n")
    print(f"Saved SMILES to {smiles_path}")
    
    # Also save a smaller sample for quick testing
    if len(fingerprints) > 1000:
        sample_fp = fingerprints[:1000]
        sample_smiles = smiles[:1000]
        
        sample_fp_path = DATA_DIR / f"chembl_sample_fingerprints_{fp_size}bit.npy"
        sample_smiles_path = DATA_DIR / f"chembl_sample_smiles_{fp_size}bit.txt"
        
        np.save(sample_fp_path, sample_fp)
        with open(sample_smiles_path, 'w') as f:
            for s in sample_smiles:
                f.write(f"{s}\n")
        
        print(f"Saved sample (1000 molecules) to {sample_fp_path}")
    
    return fp_path, smiles_path

def main():
    """Main function to download and prepare dataset."""
    print("=" * 70)
    print("ChEMBL Dataset Preparation for Tanimoto-SIMD Benchmarking")
    print("=" * 70)
    
    # Step 1: Download dataset
    dataset_path = download_chembl_dataset()
    
    # Step 2: Load SMILES
    smiles_list = load_smiles_from_file(dataset_path)
    
    if not smiles_list:
        print("ERROR: No SMILES loaded. Exiting.")
        return
    
    # Step 3: Generate fingerprints for each size
    for fp_size in FINGERPRINT_SIZES:
        print(f"\n{'='*50}")
        print(f"Processing {fp_size}-bit fingerprints")
        print(f"{'='*50}")
        
        result = generate_fingerprints(smiles_list, fp_size)
        if result is None:
            print(f"Failed to generate {fp_size}-bit fingerprints")
            continue
        
        fingerprints, valid_smiles = result
        
        # Step 4: Save fingerprints
        fp_path, smiles_path = save_fingerprints(fingerprints, valid_smiles, fp_size)
        
        # Step 5: Calculate statistics
        print(f"\nStatistics for {fp_size}-bit fingerprints:")
        print(f"  Number of fingerprints: {len(fingerprints)}")
        print(f"  Fingerprint shape: {fingerprints.shape}")
        print(f"  Density (bits set): {fingerprints.sum() / (len(fingerprints) * fp_size):.4f}")
        print(f"  Memory size: {fingerprints.nbytes / (1024**2):.2f} MB")
    
    print("\n" + "=" * 70)
    print("Dataset preparation complete!")
    print(f"Data saved in: {DATA_DIR}/")
    print("\nFiles created:")
    for fp_size in FINGERPRINT_SIZES:
        print(f"  - chembl_fingerprints_{fp_size}bit.npy")
        print(f"  - chembl_smiles_{fp_size}bit.txt")
        print(f"  - chembl_sample_fingerprints_{fp_size}bit.npy (1000 molecules)")
    print("\nReady for benchmarking!")

if __name__ == "__main__":
    main()
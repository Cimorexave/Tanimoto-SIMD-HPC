#!/usr/bin/env python3
"""
Quick version: Create sample fingerprint dataset without downloading full ChEMBL.
This generates synthetic fingerprints for immediate testing.
"""
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data")
SAMPLE_SIZE = 50000  # Reduced for quick testing
FINGERPRINT_SIZES = [1024, 2048]

def generate_synthetic_fingerprints(n_molecules, fp_size, density=0.3):
    """Generate synthetic binary fingerprints with given density."""
    print(f"Generating {n_molecules} synthetic {fp_size}-bit fingerprints...")
    
    # Generate random binary matrix with given density
    fingerprints = np.random.binomial(1, density, size=(n_molecules, fp_size)).astype(np.uint8)
    
    print(f"  Shape: {fingerprints.shape}")
    print(f"  Actual density: {fingerprints.sum() / (n_molecules * fp_size):.4f}")
    print(f"  Memory: {fingerprints.nbytes / (1024**2):.2f} MB")
    
    return fingerprints

def generate_realistic_smiles(n_molecules):
    """Generate realistic-looking SMILES strings."""
    print(f"Generating {n_molecules} realistic SMILES...")
    
    # Common organic molecule fragments
    fragments = [
        "C", "CC", "CCC", "CCCC", "C(C)C", "C(C)(C)C",
        "C=O", "C=C", "C#C", "CCO", "CCN", "CC(=O)O",
        "c1ccccc1", "c1ccc(O)cc1", "c1cc(O)c(O)cc1",
        "C1CCCCC1", "C1CCCC1", "C1CCC1",
        "NC(=O)C", "OC(=O)C", "SC(=O)C",
        "Cl", "Br", "F", "I", "N", "O", "S"
    ]
    
    smiles_list = []
    for i in range(n_molecules):
        # Combine 3-5 random fragments
        n_frags = np.random.randint(3, 6)
        selected = np.random.choice(fragments, n_frags, replace=True)
        smiles = "".join(selected)
        
        # Add some branching
        if np.random.random() > 0.7:
            smiles = f"C({smiles})C"
        
        smiles_list.append(smiles)
    
    return smiles_list

def main():
    """Main function to create synthetic dataset."""
    print("=" * 70)
    print("Synthetic Fingerprint Dataset Creation for Tanimoto-SIMD Benchmarking")
    print("=" * 70)
    
    DATA_DIR.mkdir(exist_ok=True)
    
    # Generate datasets for each fingerprint size
    for fp_size in FINGERPRINT_SIZES:
        print(f"\n{'='*50}")
        print(f"Processing {fp_size}-bit fingerprints")
        print(f"{'='*50}")
        
        # Generate synthetic fingerprints
        fingerprints = generate_synthetic_fingerprints(SAMPLE_SIZE, fp_size)
        
        # Generate realistic SMILES
        smiles = generate_realistic_smiles(SAMPLE_SIZE)
        
        # Save fingerprints
        fp_path = DATA_DIR / f"synthetic_fingerprints_{fp_size}bit.npy"
        np.save(fp_path, fingerprints)
        print(f"Saved fingerprints to {fp_path}")
        
        # Save SMILES
        smiles_path = DATA_DIR / f"synthetic_smiles_{fp_size}bit.txt"
        with open(smiles_path, 'w') as f:
            for s in smiles:
                f.write(f"{s}\n")
        print(f"Saved SMILES to {smiles_path}")
        
        # Save smaller sample for quick testing
        sample_size = min(1000, SAMPLE_SIZE)
        sample_fp = fingerprints[:sample_size]
        sample_smiles = smiles[:sample_size]
        
        sample_fp_path = DATA_DIR / f"synthetic_sample_fingerprints_{fp_size}bit.npy"
        sample_smiles_path = DATA_DIR / f"synthetic_sample_smiles_{fp_size}bit.txt"
        
        np.save(sample_fp_path, sample_fp)
        with open(sample_smiles_path, 'w') as f:
            for s in sample_smiles:
                f.write(f"{s}\n")
        
        print(f"Saved sample ({sample_size} molecules) to {sample_fp_path}")
        
        # Also save a tiny test set (100 molecules)
        tiny_fp = fingerprints[:100]
        tiny_smiles = smiles[:100]
        
        tiny_fp_path = DATA_DIR / f"test_fingerprints_{fp_size}bit.npy"
        tiny_smiles_path = DATA_DIR / f"test_smiles_{fp_size}bit.txt"
        
        np.save(tiny_fp_path, tiny_fp)
        with open(tiny_smiles_path, 'w') as f:
            for s in tiny_smiles:
                f.write(f"{s}\n")
        
        print(f"Saved test set (100 molecules) to {tiny_fp_path}")
    
    print("\n" + "=" * 70)
    print("Synthetic dataset creation complete!")
    print(f"Data saved in: {DATA_DIR}/")
    print("\nFiles created for each fingerprint size (1024, 2048):")
    print("  - synthetic_fingerprints_[size]bit.npy (50,000 molecules)")
    print("  - synthetic_smiles_[size]bit.txt")
    print("  - synthetic_sample_fingerprints_[size]bit.npy (1,000 molecules)")
    print("  - test_fingerprints_[size]bit.npy (100 molecules)")
    print("\nReady for benchmarking!")

if __name__ == "__main__":
    main()
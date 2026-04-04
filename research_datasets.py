#!/usr/bin/env python3
"""Research available molecular datasets for fingerprint generation."""
import sys
import os
from pathlib import Path

print("Researching molecular datasets for fingerprint benchmarking...")
print("=" * 70)

# Common molecular datasets for cheminformatics benchmarking
datasets = {
    "zinc20": {
        "description": "ZINC20 database - commercial compounds for virtual screening",
        "size": "~1.3 billion compounds",
        "availability": "Download subsets available",
        "url": "https://zinc20.docking.org/",
        "format": "SMILES, SDF"
    },
    "chembl": {
        "description": "ChEMBL database - bioactive molecules with drug-like properties",
        "size": "~2 million compounds",
        "availability": "Public download",
        "url": "https://www.ebi.ac.uk/chembl/",
        "format": "SMILES, SDF"
    },
    "pubchem": {
        "description": "PubChem - largest public chemical database",
        "size": "~111 million compounds",
        "availability": "Public download (large)",
        "url": "https://pubchem.ncbi.nlm.nih.gov/",
        "format": "SMILES, SDF"
    },
    "mcule": {
        "description": "Mcule database - commercially available compounds",
        "size": "~10 million compounds",
        "availability": "Free subset available",
        "url": "https://mcule.com/",
        "format": "SMILES, SDF"
    },
    "drugbank": {
        "description": "DrugBank - approved drugs and drug candidates",
        "size": "~14,000 drugs",
        "availability": "Requires registration",
        "url": "https://go.drugbank.com/",
        "format": "SMILES, SDF"
    },
    "gdb17": {
        "description": "GDB-17 - enumeration of organic molecules up to 17 atoms",
        "size": "166 billion molecules (subsets available)",
        "availability": "Subsets available for download",
        "url": "http://gdb.unibe.ch/downloads/",
        "format": "SMILES"
    }
}

print("Available molecular datasets for fingerprint benchmarking:")
print("-" * 70)
for name, info in datasets.items():
    print(f"\n{name.upper()}:")
    print(f"  Description: {info['description']}")
    print(f"  Size: {info['size']}")
    print(f"  Availability: {info['availability']}")
    print(f"  URL: {info['url']}")
    print(f"  Format: {info['format']}")

print("\n" + "=" * 70)
print("Recommended approach for benchmarking:")
print("1. Use ChEMBL (2M compounds) - good balance of size and availability")
print("2. Use ZINC20 subset (e.g., 1M compounds) - diverse chemical space")
print("3. Generate Morgan fingerprints (ECFP-like) with RDKit")
print("4. Convert to 1024-bit and 2048-bit binary fingerprints")
print("5. Save as NumPy arrays for efficient loading")

print("\n" + "=" * 70)
print("Checking local environment for dataset download capabilities...")

# Check if we have requests library for downloading
try:
    import requests
    print("[OK] requests library available for downloading datasets")
except ImportError:
    print("[WARNING] requests library not installed")
    print("  Install with: pip install requests")

# Check if we have pandas for data processing
try:
    import pandas as pd
    print("[OK] pandas library available for data processing")
except ImportError:
    print("[WARNING] pandas library not installed")
    print("  Install with: pip install pandas")

# Check disk space
import shutil
total, used, free = shutil.disk_usage("/")
print(f"\nDisk space available: {free // (2**30)} GB")

print("\n" + "=" * 70)
print("Next steps:")
print("1. Download ChEMBL dataset (SMILES format)")
print("2. Generate Morgan fingerprints using RDKit")
print("3. Convert to binary fingerprints (1024-bit and 2048-bit)")
print("4. Save as compressed NumPy arrays for benchmarking")
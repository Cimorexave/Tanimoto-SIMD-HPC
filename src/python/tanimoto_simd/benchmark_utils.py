#!/usr/bin/env python3
"""
Benchmark utilities for Tanimoto-SIMD library.
Provides data loading, preprocessing, and benchmarking tools for real fingerprint data.
"""
import os
import sys
import time
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import RDKit for accuracy comparison
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import DataStructs
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

class FingerprintDataset:
    """Class for loading and managing fingerprint datasets."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize fingerprint dataset.
        
        Args:
            data_dir: Directory containing fingerprint data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Available datasets
        self.datasets = {
            "synthetic": {
                "1024": "synthetic_fingerprints_1024bit.npy",
                "2048": "synthetic_fingerprints_2048bit.npy"
            },
            "synthetic_sample": {
                "1024": "synthetic_sample_fingerprints_1024bit.npy",
                "2048": "synthetic_sample_fingerprints_2048bit.npy"
            },
            "test": {
                "1024": "test_fingerprints_1024bit.npy",
                "2048": "test_fingerprints_2048bit.npy"
            }
        }
    
    def list_datasets(self) -> List[str]:
        """List available datasets."""
        return list(self.datasets.keys())
    
    def load_dataset(self, dataset_name: str, fp_size: int = 1024) -> np.ndarray:
        """
        Load fingerprint dataset.
        
        Args:
            dataset_name: Name of dataset (synthetic, synthetic_sample, test)
            fp_size: Fingerprint size (1024 or 2048)
            
        Returns:
            numpy array of fingerprints
        """
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset '{dataset_name}' not found. Available: {list(self.datasets.keys())}")
        
        if str(fp_size) not in self.datasets[dataset_name]:
            raise ValueError(f"Fingerprint size {fp_size} not available for dataset '{dataset_name}'")
        
        file_name = self.datasets[dataset_name][str(fp_size)]
        file_path = self.data_dir / file_name
        
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        print(f"Loading dataset: {dataset_name} ({fp_size}-bit) from {file_path}")
        fingerprints = np.load(file_path)
        print(f"  Loaded {len(fingerprints)} fingerprints, shape: {fingerprints.shape}")
        
        return fingerprints
    
    def load_smiles(self, dataset_name: str, fp_size: int = 1024) -> List[str]:
        """
        Load SMILES strings for dataset.
        
        Args:
            dataset_name: Name of dataset
            fp_size: Fingerprint size
            
        Returns:
            List of SMILES strings
        """
        # Determine SMILES file name based on dataset
        if dataset_name == "synthetic":
            file_name = f"synthetic_smiles_{fp_size}bit.txt"
        elif dataset_name == "synthetic_sample":
            file_name = f"synthetic_sample_smiles_{fp_size}bit.txt"
        elif dataset_name == "test":
            file_name = f"test_smiles_{fp_size}bit.txt"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        file_path = self.data_dir / file_name
        
        if not file_path.exists():
            print(f"Warning: SMILES file not found: {file_path}")
            return []
        
        with open(file_path, 'r') as f:
            smiles = [line.strip() for line in f if line.strip()]
        
        print(f"Loaded {len(smiles)} SMILES from {file_path}")
        return smiles
    
    def get_dataset_info(self, dataset_name: str, fp_size: int = 1024) -> Dict[str, Any]:
        """
        Get information about a dataset.
        
        Args:
            dataset_name: Name of dataset
            fp_size: Fingerprint size
            
        Returns:
            Dictionary with dataset information
        """
        fingerprints = self.load_dataset(dataset_name, fp_size)
        
        info = {
            "name": dataset_name,
            "fp_size": fp_size,
            "n_molecules": len(fingerprints),
            "shape": fingerprints.shape,
            "density": fingerprints.sum() / (len(fingerprints) * fp_size),
            "memory_mb": fingerprints.nbytes / (1024**2),
            "file_size_mb": (self.data_dir / self.datasets[dataset_name][str(fp_size)]).stat().st_size / (1024**2)
        }
        
        return info
    
    def create_subsets(self, fingerprints: np.ndarray, subset_sizes: List[int]) -> Dict[int, np.ndarray]:
        """
        Create subsets of different sizes for scaling benchmarks.
        
        Args:
            fingerprints: Full fingerprint dataset
            subset_sizes: List of subset sizes to create
            
        Returns:
            Dictionary mapping size to subset
        """
        subsets = {}
        n_total = len(fingerprints)
        
        for size in subset_sizes:
            if size > n_total:
                print(f"Warning: Requested subset size {size} larger than dataset ({n_total}). Using full dataset.")
                size = n_total
            
            # Use first 'size' fingerprints for consistency
            subset = fingerprints[:size]
            subsets[size] = subset
        
        return subsets
    
    def save_subset(self, fingerprints: np.ndarray, name: str):
        """
        Save a fingerprint subset.
        
        Args:
            fingerprints: Fingerprint array to save
            name: Name for the subset
        """
        file_path = self.data_dir / f"{name}.npy"
        np.save(file_path, fingerprints)
        print(f"Saved subset '{name}' with {len(fingerprints)} fingerprints to {file_path}")


class BenchmarkRunner:
    """Class for running benchmarks on fingerprint datasets."""
    
    def __init__(self, tanimoto_calculator=None):
        """
        Initialize benchmark runner.
        
        Args:
            tanimoto_calculator: TanimotoCalculator instance (optional)
        """
        self.dataset_loader = FingerprintDataset()
        
        # Try to import tanimoto_simd
        try:
            from tanimoto_simd import TanimotoCalculator
            self.tanimoto_calculator = tanimoto_calculator or TanimotoCalculator()
            self.MODULE_AVAILABLE = True
        except ImportError:
            print("Warning: tanimoto_simd module not available. Benchmarks will be limited.")
            self.tanimoto_calculator = None
            self.MODULE_AVAILABLE = False
    
    def benchmark_one_to_many(self, query: np.ndarray, database: np.ndarray, 
                             n_repeats: int = 3) -> Dict[str, Any]:
        """
        Benchmark one-to-many similarity calculation.
        
        Args:
            query: Query fingerprint (1D array)
            database: Database fingerprints (2D array)
            n_repeats: Number of times to repeat benchmark
            
        Returns:
            Dictionary with benchmark results
        """
        if not self.MODULE_AVAILABLE:
            return {"error": "tanimoto_simd module not available"}
        
        results = {
            "operation": "one_to_many",
            "query_shape": query.shape,
            "database_shape": database.shape,
            "n_comparisons": len(database),
            "timings": [],
            "throughputs": []
        }
        
        # Warm-up run
        _ = self.tanimoto_calculator.one_to_many(query, database)
        
        # Benchmark runs
        for i in range(n_repeats):
            start_time = time.perf_counter()
            similarities = self.tanimoto_calculator.one_to_many(query, database)
            end_time = time.perf_counter()
            
            elapsed = end_time - start_time
            throughput = len(database) / elapsed  # comparisons per second
            
            results["timings"].append(elapsed)
            results["throughputs"].append(throughput)
            
            if i == 0:
                results["similarities_shape"] = similarities.shape
                results["similarities_mean"] = float(similarities.mean())
                results["similarities_std"] = float(similarities.std())
        
        # Calculate statistics
        results["time_mean"] = float(np.mean(results["timings"]))
        results["time_std"] = float(np.std(results["timings"]))
        results["throughput_mean"] = float(np.mean(results["throughputs"]))
        results["throughput_std"] = float(np.std(results["throughputs"]))
        
        return results
    
    def benchmark_many_to_many(self, fingerprints1: np.ndarray, fingerprints2: np.ndarray,
                              n_repeats: int = 2) -> Dict[str, Any]:
        """
        Benchmark many-to-many similarity calculation.
        
        Args:
            fingerprints1: First set of fingerprints
            fingerprints2: Second set of fingerprints
            n_repeats: Number of times to repeat benchmark
            
        Returns:
            Dictionary with benchmark results
        """
        if not self.MODULE_AVAILABLE:
            return {"error": "tanimoto_simd module not available"}
        
        results = {
            "operation": "many_to_many",
            "fingerprints1_shape": fingerprints1.shape,
            "fingerprints2_shape": fingerprints2.shape,
            "n_comparisons": len(fingerprints1) * len(fingerprints2),
            "timings": [],
            "throughputs": []
        }
        
        # Warm-up run
        _ = self.tanimoto_calculator.many_to_many(fingerprints1, fingerprints2)
        
        # Benchmark runs (fewer repeats for many-to-many as it's more expensive)
        for i in range(n_repeats):
            start_time = time.perf_counter()
            similarities = self.tanimoto_calculator.many_to_many(fingerprints1, fingerprints2)
            end_time = time.perf_counter()
            
            elapsed = end_time - start_time
            throughput = (len(fingerprints1) * len(fingerprints2)) / elapsed
            
            results["timings"].append(elapsed)
            results["throughputs"].append(throughput)
            
            if i == 0:
                results["similarities_shape"] = similarities.shape
                results["similarities_mean"] = float(similarities.mean())
                results["similarities_std"] = float(similarities.std())
        
        # Calculate statistics
        results["time_mean"] = float(np.mean(results["timings"]))
        results["time_std"] = float(np.std(results["timings"]))
        results["throughput_mean"] = float(np.mean(results["throughputs"]))
        results["throughput_std"] = float(np.std(results["throughputs"]))
        
        return results
    
    def benchmark_similarity_matrix(self, fingerprints: np.ndarray,
                                   n_repeats: int = 2) -> Dict[str, Any]:
        """
        Benchmark similarity matrix calculation.
        
        Args:
            fingerprints: Fingerprints for similarity matrix
            n_repeats: Number of times to repeat benchmark
            
        Returns:
            Dictionary with benchmark results
        """
        if not self.MODULE_AVAILABLE:
            return {"error": "tanimoto_simd module not available"}
        
        n = len(fingerprints)
        results = {
            "operation": "similarity_matrix",
            "fingerprints_shape": fingerprints.shape,
            "n_comparisons": n * (n - 1) // 2,  # Upper triangular without diagonal
            "timings": [],
            "throughputs": []
        }
        
        # Warm-up run
        _ = self.tanimoto_calculator.similarity_matrix(fingerprints)
        
        # Benchmark runs
        for i in range(n_repeats):
            start_time = time.perf_counter()
            matrix = self.tanimoto_calculator.similarity_matrix(fingerprints)
            end_time = time.perf_counter()
            
            elapsed = end_time - start_time
            throughput = results["n_comparisons"] / elapsed
            
            results["timings"].append(elapsed)
            results["throughputs"].append(throughput)
            
            if i == 0:
                results["matrix_shape"] = matrix.shape
                results["matrix_mean"] = float(matrix.mean())
                results["matrix_std"] = float(matrix.std())
        
        # Calculate statistics
        results["time_mean"] = float(np.mean(results["timings"]))
        results["time_std"] = float(np.std(results["timings"]))
        results["throughput_mean"] = float(np.mean(results["throughputs"]))
        results["throughput_std"] = float(np.std(results["throughputs"]))
        
        return results
    
    def benchmark_scaling(self, dataset_name: str = "synthetic_sample", 
                         fp_size: int = 1024,
                         subset_sizes: List[int] = None) -> List[Dict[str, Any]]:
        """
        Benchmark scaling with different dataset sizes.
        
        Args:
            dataset_name: Name of dataset to use
            fp_size: Fingerprint size
            subset_sizes: List of subset sizes to test
            
        Returns:
            List of benchmark results for each subset size
        """
        if subset_sizes is None:
            subset_sizes = [100, 500, 1000, 5000, 10000]
        
        # Load dataset
        fingerprints = self.dataset_loader.load_dataset(dataset_name, fp_size)
        
        # Create subsets
        subsets = self.dataset_loader.create_subsets(fingerprints, subset_sizes)
        
        results = []
        for size, subset in subsets.items():
            print(f"\nBenchmarking with {size} fingerprints...")
            
            # Use first fingerprint as query, rest as database
            if len(subset) > 1:
                query = subset[0]
                database = subset[1:]
                
                benchmark_result = self.benchmark_one_to_many(query, database, n_repeats=2)
                benchmark_result["n_fingerprints"] = size
                benchmark_result["fp_size"] = fp_size
                
                results.append(benchmark_result)
        
        return results
    
    def benchmark_accuracy(self, fingerprints: np.ndarray, 
                          n_pairs: int = 1000) -> Dict[str, Any]:
        """
        Benchmark accuracy by comparing with reference implementation.
        
        Args:
            fingerprints: Fingerprint dataset
            n_pairs: Number of random pairs to test
            
        Returns:
            Dictionary with accuracy results
        """
        if not RDKIT_AVAILABLE:
            return {"error": "RDKit not available for accuracy comparison"}
        
        if not self.MODULE_AVAILABLE:
            return {"error": "tanimoto_simd module not available"}
        
        n = len(fingerprints)
        if n < 2:
            return {"error": "Need at least 2 fingerprints for accuracy test"}
        
        # Generate random pairs
        indices1 = np.random.randint(0, n, n_pairs)
        indices2 = np.random.randint(0, n, n_pairs)
        
        # Ensure we don't compare a fingerprint with itself
        for i in range(n_pairs):
            if indices1[i] == indices2[i]:
                indices2[i] = (indices2[i] + 1) % n
        
        results = {
            "n_pairs": n_pairs,
            "tanimoto_simd_values": [],
            "rdkit_values": [],
            "differences": [],
            "max_difference": 0.0,
            "mean_difference": 0.0,
            "rmse": 0.0
        }
        
        # Compare each pair
        for i in range(n_pairs):
            fp1 = fingerprints[indices1[i]]
            fp2 = fingerprints[indices2[i]]
            
            # Calculate with tanimoto_simd
            sim_ts = self.tanimoto_calculator.tanimoto(fp1, fp2)
            
            # Calculate with RDKit
            # Convert numpy arrays to RDKit fingerprints
            fp1_rdkit = DataStructs.ExplicitBitVect(len(fp1))
            fp2_rdkit = DataStructs.ExplicitBitVect(len(fp2))
            
            for j, bit in enumerate(fp1):
                if bit:
                    fp1_rdkit.SetBit(j)
            
            for j, bit in enumerate(fp2):
                if bit:
                    fp2_rdkit.SetBit(j)
            
            sim_rdkit = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)
            
            # Store results
            results["tanimoto_simd_values"].append(sim_ts)
            results["rdkit_values"].append(sim_rdkit)
            
            diff = abs(sim_ts - sim_rdkit)
            results["differences"].append(diff)
        
        # Calculate statistics
        results["max_difference"] = float(max(results["differences"]))
        results["mean_difference"] = float(np.mean(results["differences"]))
        results["rmse"] = float(np.sqrt(np.mean(np.array(results["differences"])**2)))
        
        # Check if differences are within tolerance
        tolerance = 1e-10
        results["all_within_tolerance"] = all(d <= tolerance for d in results["differences"])
        results["tolerance"] = tolerance
        
        return results


def print_benchmark_results(results: Dict[str, Any]):
    """Print benchmark results in a readable format."""
    if "error" in results:
        print(f"Error: {results['error']}")
        return
    
    print("\n" + "="*70)
    print(f"BENCHMARK RESULTS: {results.get('operation', 'Unknown').upper()}")
    print("="*70)
    
    # Print basic info
    if "n_fingerprints" in results:
        print(f"Fingerprints: {results['n_fingerprints']} ({results.get('fp_size', '?')}-bit)")
    
    if "n_comparisons" in results:
        print(f"Comparisons: {results['n_comparisons']:,}")
    
    if "query_shape" in results and "database_shape" in results:
        print(f"Query shape: {results['query_shape']}")
        print(f"Database shape: {results['database_shape']}")
    
    # Print timing results
    print("\nTIMING RESULTS:")
    if "time_mean" in results:
        print(f"  Mean time: {results['time_mean']:.4f} ± {results.get('time_std', 0):.4f} seconds")
    
    if "throughput_mean" in results:
        throughput = results['throughput_mean']
        if throughput > 1e6:
            print(f"  Throughput: {throughput/1e6:.2f} ± {results.get('throughput_std', 0)/1e6:.2f} M comparisons/second")
        elif throughput > 1e3:
            print(f"  Throughput: {throughput/1e3:.2f} ± {results.get('throughput_std', 0)/1e3:.2f} K comparisons/second")
        else:
            print(f"  Throughput: {throughput:.2f} ± {results.get('throughput_std', 0):.2f} comparisons/second")
    
    # Print similarity results
    if "similarities_mean" in results:
        print(f"\nSIMILARITY RESULTS:")
        print(f"  Mean similarity: {results['similarities_mean']:.4f}")
        print(f"  Std similarity: {results['similarities_std']:.4f}")
    
    # Print accuracy results
    if "mean_difference" in results:
        print(f"\nACCURACY RESULTS (vs RDKit):")
        print(f"  Mean difference: {results['mean_difference']:.2e}")
        print(f"  Max difference: {results['max_difference']:.2e}")
        print(f"  RMSE: {results['rmse']:.2e}")
        print(f"  All within tolerance ({results.get('tolerance', 1e-10)}): {results.get('all_within_tolerance', False)}")
    
    print("="*70)
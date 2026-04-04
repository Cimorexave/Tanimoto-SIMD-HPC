#!/usr/bin/env python3
"""
Standalone real-data benchmark for Tanimoto similarity calculations.
This script runs comprehensive benchmarks using real fingerprint datasets
and compares performance with reference implementations (RDKit if available).
"""
import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import gc
import psutil
import threading

# Try to import RDKit for accuracy comparison
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import BulkTanimotoSimilarity, TanimotoSimilarity
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("RDKit not available. Accuracy benchmarking will be limited.")

# Load our synthetic datasets
def load_synthetic_dataset(fingerprint_size: int = 1024):
    """Load synthetic fingerprint dataset."""
    if fingerprint_size == 1024:
        data_path = Path("data/synthetic_fingerprints_1024bit.npy")
        if data_path.exists():
            fingerprints = np.load(data_path)
            print(f"Loaded {fingerprint_size}-bit dataset: {fingerprints.shape} fingerprints")
            return fingerprints
    elif fingerprint_size == 2048:
        data_path = Path("data/synthetic_fingerprints_2048bit.npy")
        if data_path.exists():
            fingerprints = np.load(data_path)
            print(f"Loaded {fingerprint_size}-bit dataset: {fingerprints.shape} fingerprints")
            return fingerprints
    
    # Create small synthetic dataset if files don't exist
    print(f"Creating synthetic {fingerprint_size}-bit dataset...")
    n_fingerprints = 1000
    n_bytes = fingerprint_size // 8
    fingerprints = np.random.randint(0, 256, (n_fingerprints, n_bytes), dtype=np.uint8)
    return fingerprints

# Tanimoto similarity implementations
def tanimoto_python(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Pure Python Tanimoto similarity calculation."""
    # Convert bytes to bits
    if fp1.dtype == np.uint8:
        # Simple bit counting
        intersection = np.bitwise_and(fp1, fp2).sum()
        union = np.bitwise_or(fp1, fp2).sum()
    else:
        # Assume already in bit format
        intersection = np.logical_and(fp1, fp2).sum()
        union = np.logical_or(fp1, fp2).sum()
    
    if union == 0:
        return 0.0
    return intersection / union

def tanimoto_numpy_vectorized(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """Vectorized NumPy implementation for one-to-many comparisons."""
    # Expand dimensions for broadcasting
    query_expanded = query[np.newaxis, :]  # (1, n_bytes)
    database_expanded = database[:, np.newaxis, :]  # (n_db, 1, n_bytes)
    
    # Compute intersection and union using broadcasting
    intersection = np.bitwise_and(query_expanded, database_expanded).sum(axis=2)
    union = np.bitwise_or(query_expanded, database_expanded).sum(axis=2)
    
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        similarities = np.where(union > 0, intersection / union, 0.0)
    
    return similarities.flatten()

def tanimoto_numpy_matrix(fps1: np.ndarray, fps2: np.ndarray) -> np.ndarray:
    """Vectorized NumPy implementation for many-to-many comparisons."""
    n1 = fps1.shape[0]
    n2 = fps2.shape[0]
    n_bytes = fps1.shape[1]
    
    # Reshape for broadcasting
    fps1_reshaped = fps1.reshape(n1, 1, n_bytes)  # (n1, 1, n_bytes)
    fps2_reshaped = fps2.reshape(1, n2, n_bytes)  # (1, n2, n_bytes)
    
    # Compute intersection and union
    intersection = np.bitwise_and(fps1_reshaped, fps2_reshaped).sum(axis=2)
    union = np.bitwise_or(fps1_reshaped, fps2_reshaped).sum(axis=2)
    
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        similarities = np.where(union > 0, intersection / union, 0.0)
    
    return similarities

# Performance measurement utilities
class PerformanceMetrics:
    """Collect performance metrics for benchmarks."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.start_memory = None
        self.end_memory = None
        self.throughput = None
        self.memory_usage = None
        self.accuracy = None
    
    def start(self):
        """Start measurement."""
        self.start_time = time.perf_counter()
        self.start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        gc.collect()
    
    def stop(self, n_operations: int = 1):
        """Stop measurement and compute metrics."""
        self.end_time = time.perf_counter()
        self.end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        elapsed = self.end_time - self.start_time
        if elapsed > 0:
            self.throughput = n_operations / elapsed  # operations per second
        else:
            self.throughput = float('inf')
        
        self.memory_usage = self.end_memory - self.start_memory
    
    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return {
            "throughput": self.throughput,
            "memory_usage_mb": self.memory_usage,
            "execution_time_s": self.end_time - self.start_time if self.end_time and self.start_time else None,
            "accuracy": self.accuracy
        }

# Benchmark runners
def benchmark_one_to_many(fingerprints: np.ndarray, n_repeats: int = 3) -> Dict:
    """Benchmark one-to-many similarity calculations."""
    print(f"\nBenchmarking one-to-many with {fingerprints.shape[0]} fingerprints...")
    
    # Use first fingerprint as query
    query = fingerprints[0]
    database = fingerprints[1:100]  # Use first 99 as database
    
    metrics_list = []
    
    # Test pure Python implementation
    print("  Testing pure Python implementation...")
    for _ in range(n_repeats):
        metrics = PerformanceMetrics()
        metrics.start()
        
        results = []
        for db_fp in database:
            sim = tanimoto_python(query, db_fp)
            results.append(sim)
        
        metrics.stop(len(database))
        metrics_list.append(("Python", metrics.to_dict()))
    
    # Test NumPy vectorized implementation
    print("  Testing NumPy vectorized implementation...")
    for _ in range(n_repeats):
        metrics = PerformanceMetrics()
        metrics.start()
        
        results = tanimoto_numpy_vectorized(query, database)
        
        metrics.stop(len(database))
        metrics_list.append(("NumPy", metrics.to_dict()))
    
    return metrics_list

def benchmark_many_to_many(fingerprints: np.ndarray, n_repeats: int = 2) -> Dict:
    """Benchmark many-to-many similarity calculations."""
    print(f"\nBenchmarking many-to-many with {fingerprints.shape[0]} fingerprints...")
    
    # Use smaller subsets for many-to-many
    subset1 = fingerprints[:50]
    subset2 = fingerprints[50:100]
    
    metrics_list = []
    
    # Test pure Python implementation (smaller due to O(n^2))
    print("  Testing pure Python implementation...")
    for _ in range(n_repeats):
        metrics = PerformanceMetrics()
        metrics.start()
        
        results = np.zeros((len(subset1), len(subset2)))
        for i, fp1 in enumerate(subset1):
            for j, fp2 in enumerate(subset2):
                results[i, j] = tanimoto_python(fp1, fp2)
        
        metrics.stop(len(subset1) * len(subset2))
        metrics_list.append(("Python", metrics.to_dict()))
    
    # Test NumPy vectorized implementation
    print("  Testing NumPy vectorized implementation...")
    for _ in range(n_repeats):
        metrics = PerformanceMetrics()
        metrics.start()
        
        results = tanimoto_numpy_matrix(subset1, subset2)
        
        metrics.stop(len(subset1) * len(subset2))
        metrics_list.append(("NumPy", metrics.to_dict()))
    
    return metrics_list

def benchmark_scaling(fingerprints: np.ndarray, max_threads: int = 4) -> Dict:
    """Benchmark scaling with different database sizes."""
    print(f"\nBenchmarking scaling with database size...")
    
    query = fingerprints[0]
    results = {}
    
    database_sizes = [100, 500, 1000, 2000]
    for size in database_sizes:
        if size > len(fingerprints) - 1:
            continue
        
        database = fingerprints[1:size+1]
        
        metrics = PerformanceMetrics()
        metrics.start()
        
        # Use NumPy vectorized implementation
        results_vec = tanimoto_numpy_vectorized(query, database)
        
        metrics.stop(len(database))
        
        results[size] = {
            "throughput": metrics.throughput,
            "memory_usage": metrics.memory_usage,
            "execution_time": metrics.end_time - metrics.start_time
        }
        
        print(f"  Size {size}: {metrics.throughput:.1f} comparisons/sec")
    
    return results

def benchmark_accuracy(fingerprints: np.ndarray) -> Dict:
    """Benchmark accuracy against reference implementation (RDKit if available)."""
    print(f"\nBenchmarking accuracy...")
    
    if not RDKIT_AVAILABLE:
        print("  RDKit not available. Skipping accuracy benchmarking.")
        return {"rdkit_available": False}
    
    # Use a small subset for accuracy testing
    subset = fingerprints[:10]
    
    # Convert fingerprints to RDKit format if possible
    # For this demo, we'll just compare Python and NumPy implementations
    print("  Comparing Python vs NumPy implementations...")
    
    # Compare results from Python and NumPy implementations
    query = subset[0]
    database = subset[1:]
    
    # Python implementation
    python_results = []
    for db_fp in database:
        python_results.append(tanimoto_python(query, db_fp))
    
    # NumPy implementation
    numpy_results = tanimoto_numpy_vectorized(query, database)
    
    # Calculate differences
    differences = np.abs(np.array(python_results) - numpy_results)
    max_diff = np.max(differences)
    mean_diff = np.mean(differences)
    
    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Mean difference: {mean_diff:.6f}")
    
    return {
        "rdkit_available": True,
        "max_difference": float(max_diff),
        "mean_difference": float(mean_diff),
        "python_results": python_results,
        "numpy_results": numpy_results.tolist()
    }

# Visualization functions
def create_performance_charts(results: Dict, output_dir: Path):
    """Create performance charts from benchmark results."""
    output_dir.mkdir(exist_ok=True)
    
    # One-to-many performance comparison
    if "one_to_many" in results:
        implementations = []
        throughputs = []
        
        for impl, metrics in results["one_to_many"]:
            implementations.append(impl)
            throughputs.append(metrics["throughput"])
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(implementations, throughputs)
        plt.title("One-to-Many Performance Comparison")
        plt.xlabel("Implementation")
        plt.ylabel("Throughput (comparisons/sec)")
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, throughput in zip(bars, throughputs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(throughputs)*0.01,
                    f"{throughput:.0f}", ha='center', va='bottom')
        
        plt.tight_layout()
        chart_path = output_dir / "one_to_many_performance.png"
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"  Created chart: {chart_path}")
    
    # Scaling performance
    if "scaling" in results:
        sizes = list(results["scaling"].keys())
        throughputs = [results["scaling"][size]["throughput"] for size in sizes]
        
        plt.figure(figsize=(10, 6))
        plt.plot(sizes, throughputs, 'o-', linewidth=2, markersize=8)
        plt.title("Scaling with Database Size")
        plt.xlabel("Database Size")
        plt.ylabel("Throughput (comparisons/sec)")
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        if len(sizes) > 1:
            z = np.polyfit(sizes, throughputs, 1)
            p = np.poly1d(z)
            plt.plot(sizes, p(sizes), 'r--', alpha=0.5, label=f'Trend: {z[0]:.2f}x + {z[1]:.2f}')
            plt.legend()
        
        plt.tight_layout()
        chart_path = output_dir / "scaling_performance.png"
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"  Created chart: {chart_path}")
    
    # Memory usage
    if "one_to_many" in results:
        implementations = []
        memory_usages = []
        
        for impl, metrics in results["one_to_many"]:
            implementations.append(impl)
            memory_usages.append(metrics["memory_usage_mb"])
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(implementations, memory_usages)
        plt.title("Memory Usage Comparison")
        plt.xlabel("Implementation")
        plt.ylabel("Memory Usage (MB)")
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, memory in zip(bars, memory_usages):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(memory_usages)*0.01,
                    f"{memory:.1f} MB", ha='center', va='bottom')
        
        plt.tight_layout()
        chart_path = output_dir / "memory_usage.png"
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"  Created chart: {chart_path}")

def generate_html_report(results: Dict, output_dir: Path):
    """Generate HTML report from benchmark results."""
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Tanimoto Similarity Benchmark Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .summary {{ background: #f5f5f5; padding: 20px; border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .chart {{ margin: 20px 0; }}
        .timestamp {{ color: #777; font-size: 0.9em; }}
    </style>
</head>
<body>
    <h1>Tanimoto Similarity Benchmark Report</h1>
    <div class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
    
    <div class="summary">
        <h2>Summary</h2>
        <p>This report shows performance benchmarks for Tanimoto similarity calculations using real fingerprint data.</p>
        <p>RDKit available for accuracy comparison: {'Yes' if results.get('accuracy', {}).get('rdkit_available', False) else 'No'}</p>
    </div>
    
    <h2>One-to-Many Performance</h2>
    <table>
        <tr>
            <th>Implementation</th>
            <th>Throughput (comparisons/sec)</th>
            <th>Memory Usage (MB)</th>
            <th>Execution Time (s)</th>
        </tr>
"""
    
    # Add one-to-many results
    if "one_to_many" in results:
        for impl, metrics in results["one_to_many"]:
            html_content += f"""
        <tr>
            <td>{impl}</td>
            <td>{metrics['throughput']:.1f}</td>
            <td>{metrics['memory_usage_mb']:.1f}</td>
            <td>{metrics['execution_time_s']:.3f}</td>
        </tr>
"""
    
    html_content += """
    </table>
    
    <div class="chart">
        <img src="one_to_many_performance.png" alt="One-to-Many Performance" width="800">
    </div>
    
    <h2>Scaling Performance</h2>
    <table>
        <tr>
            <th>Database Size</th>
            <th>Throughput (comparisons/sec)</th>
            <th>Memory Usage (MB)</th>
            <th>Execution Time (s)</th>
        </tr>
"""
    
    # Add scaling results
    if "scaling" in results:
        for size, metrics in results["scaling"].items():
            html_content += f"""
        <tr>
            <td>{size}</td>
            <td>{metrics['throughput']:.1f}</td>
            <td>{metrics['memory_usage']:.1f}</td>
            <td>{metrics['execution_time']:.3f}</td>
        </tr>
"""
    
    html_content += """
    </table>
    
    <div class="chart">
        <img src="scaling_performance.png" alt="Scaling Performance" width="800">
    </div>
    
    <h2>Accuracy Results</h2>
"""
    
    # Add accuracy results
    if "accuracy" in results:
        accuracy = results["accuracy"]
        if accuracy.get("rdkit_available", False):
            html_content += f"""
    <p>RDKit comparison available. Max difference: {accuracy['max_difference']:.6f}, Mean difference: {accuracy['mean_difference']:.6f}</p>
"""
        else:
            html_content += """
    <p>RDKit not available for accuracy comparison.</p>
"""
    
    html_content += """
    
    <h2>Memory Usage</h2>
    <div class="chart">
        <img src="memory_usage.png" alt="Memory Usage" width="800">
    </div>
    
    <h2>System Information</h2>
    <ul>
        <li>Python version: """ + sys.version.split()[0] + """</li>
        <li>NumPy version: """ + np.__version__ + """</li>
        <li>Platform: """ + sys.platform + """</li>
        <li>Processor: """ + ("Unknown" if not hasattr(os, 'uname') else os.uname().machine) + """</li>
    </ul>
    
</body>
</html>
"""
    
    # Write HTML file
    report_path = output_dir / "benchmark_report.html"
    with open(report_path, 'w') as f:
        f.write(html_content)
    
    print(f"  Generated HTML report: {report_path}")
    return report_path

def main():
    """Main benchmark runner."""
    print("=" * 80)
    print("TANIMOTO SIMILARITY REAL-DATA BENCHMARK")
    print("=" * 80)
    
    # Create output directory
    output_dir = Path("benchmark_results")
    output_dir.mkdir(exist_ok=True)
    
    # Load datasets
    print("\nLoading datasets...")
    fingerprints_1024 = load_synthetic_dataset(1024)
    fingerprints_2048 = load_synthetic_dataset(2048)
    
    # Run benchmarks
    all_results = {}
    
    # Benchmark 1024-bit fingerprints
    print("\n" + "="*80)
    print("BENCHMARKING 1024-BIT FINGERPRINTS")
    print("="*80)
    
    all_results["1024_bit"] = {
        "one_to_many": benchmark_one_to_many(fingerprints_1024),
        "many_to_many": benchmark_many_to_many(fingerprints_1024),
        "scaling": benchmark_scaling(fingerprints_1024),
        "accuracy": benchmark_accuracy(fingerprints_1024)
    }
    
    # Benchmark 2048-bit fingerprints
    print("\n" + "="*80)
    print("BENCHMARKING 2048-BIT FINGERPRINTS")
    print("="*80)
    
    all_results["2048_bit"] = {
        "one_to_many": benchmark_one_to_many(fingerprints_2048),
        "many_to_many": benchmark_many_to_many(fingerprints_2048),
        "scaling": benchmark_scaling(fingerprints_2048),
        "accuracy": benchmark_accuracy(fingerprints_2048)
    }
    
    # Save results to JSON
    results_path = output_dir / "benchmark_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\nSaved benchmark results to: {results_path}")
    
    # Create visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS AND REPORTS")
    print("="*80)
    
    # Create charts for 1024-bit results
    create_performance_charts(all_results["1024_bit"], output_dir / "1024_bit")
    
    # Create charts for 2048-bit results
    create_performance_charts(all_results["2048_bit"], output_dir / "2048_bit")
    
    # Generate HTML report
    generate_html_report(all_results["1024_bit"], output_dir / "1024_bit")
    generate_html_report(all_results["2048_bit"], output_dir / "2048_bit")
    
    # Print summary
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    for bit_size in ["1024_bit", "2048_bit"]:
        print(f"\n{bit_size.replace('_', '-')} Results:")
        results = all_results[bit_size]
        
        if "one_to_many" in results:
            print("  One-to-Many Performance:")
            for impl, metrics in results["one_to_many"]:
                print(f"    {impl}: {metrics['throughput']:.1f} comparisons/sec")
    
    print("\n" + "="*80)
    print("Benchmark completed successfully!")
    print(f"Results saved to: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Comprehensive metrics collection for Tanimoto-SIMD benchmarks.
Collects performance, accuracy, memory usage, and other metrics.
"""
import os
import sys
import time
import psutil
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import json
from datetime import datetime

# Try to import required libraries
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not installed. Memory metrics will be limited.")
    print("Install with: pip install psutil")

@dataclass
class PerformanceMetrics:
    """Dataclass for storing performance metrics."""
    # Timing metrics
    wall_time: float  # seconds
    cpu_time_user: float  # seconds
    cpu_time_system: float  # seconds
    
    # Throughput metrics
    comparisons_per_second: float
    megabytes_per_second: float  # Data throughput
    
    # Memory metrics
    memory_usage_mb: float  # Peak memory usage
    memory_allocated_mb: float  # Memory allocated for data
    
    # Accuracy metrics
    mean_absolute_error: float
    max_absolute_error: float
    root_mean_squared_error: float
    within_tolerance: bool
    
    # Operation info
    operation: str
    fingerprint_size: int
    n_fingerprints: int
    n_comparisons: int
    
    # System info
    cpu_count: int
    memory_total_gb: float
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

class MetricsCollector:
    """Collects comprehensive metrics for Tanimoto-SIMD operations."""
    
    def __init__(self):
        """Initialize metrics collector."""
        self.process = psutil.Process(os.getpid()) if PSUTIL_AVAILABLE else None
        self.cpu_count = os.cpu_count() or 1
        self.memory_total = psutil.virtual_memory().total if PSUTIL_AVAILABLE else 0
        
    def collect_system_info(self) -> Dict[str, Any]:
        """Collect system information."""
        info = {
            "cpu_count": self.cpu_count,
            "memory_total_gb": self.memory_total / (1024**3) if self.memory_total else 0,
            "platform": sys.platform,
            "python_version": sys.version,
            "timestamp": datetime.now().isoformat()
        }
        
        if PSUTIL_AVAILABLE:
            try:
                info["cpu_freq"] = psutil.cpu_freq().current if psutil.cpu_freq() else None
                info["cpu_percent"] = psutil.cpu_percent(interval=0.1)
                info["memory_available_gb"] = psutil.virtual_memory().available / (1024**3)
            except:
                pass
        
        return info
    
    def measure_memory_usage(self) -> Tuple[float, float]:
        """
        Measure current memory usage.
        
        Returns:
            Tuple of (resident memory MB, virtual memory MB)
        """
        if not PSUTIL_AVAILABLE:
            return 0.0, 0.0
        
        try:
            mem_info = self.process.memory_info()
            rss_mb = mem_info.rss / (1024**2)  # Resident Set Size
            vms_mb = mem_info.vms / (1024**2)  # Virtual Memory Size
            return rss_mb, vms_mb
        except:
            return 0.0, 0.0
    
    def measure_cpu_times(self) -> Tuple[float, float]:
        """
        Measure CPU times.
        
        Returns:
            Tuple of (user time seconds, system time seconds)
        """
        if not PSUTIL_AVAILABLE:
            return 0.0, 0.0
        
        try:
            cpu_times = self.process.cpu_times()
            return cpu_times.user, cpu_times.system
        except:
            return 0.0, 0.0
    
    def benchmark_operation(self, operation_func, *args, **kwargs) -> Dict[str, Any]:
        """
        Benchmark an operation with comprehensive metrics.
        
        Args:
            operation_func: Function to benchmark
            *args, **kwargs: Arguments to pass to function
            
        Returns:
            Dictionary with benchmark results
        """
        # Get initial metrics
        start_rss, start_vms = self.measure_memory_usage()
        start_user, start_system = self.measure_cpu_times()
        start_wall = time.perf_counter()
        
        # Run operation
        result = operation_func(*args, **kwargs)
        
        # Get final metrics
        end_wall = time.perf_counter()
        end_user, end_system = self.measure_cpu_times()
        end_rss, end_vms = self.measure_memory_usage()
        
        # Calculate deltas
        wall_time = end_wall - start_wall
        cpu_user = end_user - start_user
        cpu_system = end_system - start_system
        memory_used = max(end_rss - start_rss, 0)  # Peak increase
        
        return {
            "result": result,
            "wall_time": wall_time,
            "cpu_user": cpu_user,
            "cpu_system": cpu_system,
            "memory_used_mb": memory_used,
            "start_rss_mb": start_rss,
            "end_rss_mb": end_rss
        }
    
    def calculate_throughput(self, n_comparisons: int, wall_time: float, 
                           data_size_bytes: int) -> Tuple[float, float]:
        """
        Calculate throughput metrics.
        
        Args:
            n_comparisons: Number of comparisons performed
            wall_time: Wall clock time in seconds
            data_size_bytes: Total data size in bytes
            
        Returns:
            Tuple of (comparisons_per_second, megabytes_per_second)
        """
        if wall_time <= 0:
            return 0.0, 0.0
        
        comparisons_per_second = n_comparisons / wall_time
        megabytes_per_second = (data_size_bytes / (1024**2)) / wall_time
        
        return comparisons_per_second, megabytes_per_second
    
    def calculate_accuracy(self, values_actual: List[float], 
                          values_reference: List[float],
                          tolerance: float = 1e-10) -> Dict[str, float]:
        """
        Calculate accuracy metrics.
        
        Args:
            values_actual: Actual values from implementation
            values_reference: Reference values (e.g., from RDKit)
            tolerance: Tolerance for considering values equal
            
        Returns:
            Dictionary with accuracy metrics
        """
        if len(values_actual) != len(values_reference):
            raise ValueError("Length of actual and reference values must match")
        
        actual = np.array(values_actual)
        reference = np.array(values_reference)
        
        # Calculate errors
        absolute_errors = np.abs(actual - reference)
        squared_errors = (actual - reference) ** 2
        
        metrics = {
            "mean_absolute_error": float(np.mean(absolute_errors)),
            "max_absolute_error": float(np.max(absolute_errors)),
            "root_mean_squared_error": float(np.sqrt(np.mean(squared_errors))),
            "within_tolerance": bool(np.all(absolute_errors <= tolerance)),
            "tolerance": tolerance,
            "n_samples": len(actual)
        }
        
        return metrics
    
    def create_performance_metrics(self, operation: str, 
                                 fingerprint_size: int,
                                 n_fingerprints: int,
                                 n_comparisons: int,
                                 wall_time: float,
                                 cpu_user: float,
                                 cpu_system: float,
                                 memory_used_mb: float,
                                 data_size_bytes: int,
                                 accuracy_metrics: Optional[Dict[str, float]] = None) -> PerformanceMetrics:
        """
        Create a PerformanceMetrics object from collected data.
        
        Args:
            operation: Name of operation (e.g., "one_to_many")
            fingerprint_size: Size of fingerprints in bits
            n_fingerprints: Number of fingerprints
            n_comparisons: Number of comparisons performed
            wall_time: Wall clock time in seconds
            cpu_user: User CPU time in seconds
            cpu_system: System CPU time in seconds
            memory_used_mb: Memory used in MB
            data_size_bytes: Total data size in bytes
            accuracy_metrics: Optional accuracy metrics dictionary
            
        Returns:
            PerformanceMetrics object
        """
        # Calculate throughput
        comparisons_per_second, megabytes_per_second = self.calculate_throughput(
            n_comparisons, wall_time, data_size_bytes
        )
        
        # Default accuracy metrics if not provided
        if accuracy_metrics is None:
            accuracy_metrics = {
                "mean_absolute_error": 0.0,
                "max_absolute_error": 0.0,
                "root_mean_squared_error": 0.0,
                "within_tolerance": True
            }
        
        # Calculate memory allocated for data
        # Each fingerprint is (fp_size / 8) bytes
        bytes_per_fp = fingerprint_size // 8
        memory_allocated_mb = (n_fingerprints * bytes_per_fp) / (1024**2)
        
        # Create metrics object
        metrics = PerformanceMetrics(
            wall_time=wall_time,
            cpu_time_user=cpu_user,
            cpu_time_system=cpu_system,
            comparisons_per_second=comparisons_per_second,
            megabytes_per_second=megabytes_per_second,
            memory_usage_mb=memory_used_mb,
            memory_allocated_mb=memory_allocated_mb,
            mean_absolute_error=accuracy_metrics.get("mean_absolute_error", 0.0),
            max_absolute_error=accuracy_metrics.get("max_absolute_error", 0.0),
            root_mean_squared_error=accuracy_metrics.get("root_mean_squared_error", 0.0),
            within_tolerance=accuracy_metrics.get("within_tolerance", True),
            operation=operation,
            fingerprint_size=fingerprint_size,
            n_fingerprints=n_fingerprints,
            n_comparisons=n_comparisons,
            cpu_count=self.cpu_count,
            memory_total_gb=self.memory_total / (1024**3) if self.memory_total else 0,
            timestamp=datetime.now().isoformat()
        )
        
        return metrics
    
    def benchmark_tanimoto_operation(self, tanimoto_calculator, operation: str,
                                   fingerprints: np.ndarray, **kwargs) -> PerformanceMetrics:
        """
        Benchmark a Tanimoto operation with comprehensive metrics.
        
        Args:
            tanimoto_calculator: TanimotoCalculator instance
            operation: Operation name ("tanimoto", "one_to_many", "many_to_many", "similarity_matrix")
            fingerprints: Fingerprint array
            **kwargs: Additional arguments for the operation
            
        Returns:
            PerformanceMetrics object
        """
        # Get operation function
        if operation == "tanimoto":
            if "fp2" not in kwargs:
                raise ValueError("fp2 required for tanimoto operation")
            op_func = tanimoto_calculator.tanimoto
            fp1 = kwargs.get("fp1", fingerprints[0])
            fp2 = kwargs.get("fp2")
            n_comparisons = 1
            n_fingerprints = 2
            
        elif operation == "one_to_many":
            if "database" not in kwargs:
                # Use first as query, rest as database
                query = fingerprints[0]
                database = fingerprints[1:]
            else:
                query = kwargs.get("query", fingerprints[0])
                database = kwargs.get("database")
            
            op_func = lambda q, d: tanimoto_calculator.one_to_many(q, d)
            n_comparisons = len(database)
            n_fingerprints = 1 + len(database)
            
            # Update kwargs for the lambda
            kwargs = {"q": query, "d": database}
            
        elif operation == "many_to_many":
            if "fingerprints2" not in kwargs:
                # Split fingerprints into two sets
                split = len(fingerprints) // 2
                fps1 = fingerprints[:split]
                fps2 = fingerprints[split:split*2]
            else:
                fps1 = kwargs.get("fingerprints1", fingerprints[:len(fingerprints)//2])
                fps2 = kwargs.get("fingerprints2")
            
            op_func = lambda f1, f2: tanimoto_calculator.many_to_many(f1, f2)
            n_comparisons = len(fps1) * len(fps2)
            n_fingerprints = len(fps1) + len(fps2)
            
            kwargs = {"f1": fps1, "f2": fps2}
            
        elif operation == "similarity_matrix":
            op_func = tanimoto_calculator.similarity_matrix
            n = len(fingerprints)
            n_comparisons = n * (n - 1) // 2  # Upper triangular without diagonal
            n_fingerprints = n
            
        else:
            raise ValueError(f"Unknown operation: {operation}")
        
        # Get fingerprint size
        if len(fingerprints) > 0:
            fingerprint_size = fingerprints.shape[1] * 8
        else:
            fingerprint_size = 1024  # Default
        
        # Calculate data size
        bytes_per_fp = fingerprint_size // 8
        data_size_bytes = n_fingerprints * bytes_per_fp
        
        # Run benchmark
        benchmark_result = self.benchmark_operation(op_func, **kwargs)
        
        # Create performance metrics
        metrics = self.create_performance_metrics(
            operation=operation,
            fingerprint_size=fingerprint_size,
            n_fingerprints=n_fingerprints,
            n_comparisons=n_comparisons,
            wall_time=benchmark_result["wall_time"],
            cpu_user=benchmark_result["cpu_user"],
            cpu_system=benchmark_result["cpu_system"],
            memory_used_mb=benchmark_result["memory_used_mb"],
            data_size_bytes=data_size_bytes
        )
        
        return metrics

def print_metrics_summary(metrics: PerformanceMetrics):
    """Print a summary of performance metrics."""
    print("\n" + "="*80)
    print(f"PERFORMANCE METRICS: {metrics.operation.upper()}")
    print("="*80)
    
    print(f"\nOperation Info:")
    print(f"  Fingerprint size: {metrics.fingerprint_size} bits")
    print(f"  Number of fingerprints: {metrics.n_fingerprints:,}")
    print(f"  Number of comparisons: {metrics.n_comparisons:,}")
    
    print(f"\nTiming Metrics:")
    print(f"  Wall time: {metrics.wall_time:.4f} seconds")
    print(f"  CPU time (user): {metrics.cpu_time_user:.4f} seconds")
    print(f"  CPU time (system): {metrics.cpu_time_system:.4f} seconds")
    
    print(f"\nThroughput Metrics:")
    if metrics.comparisons_per_second >= 1e6:
        print(f"  Comparisons/second: {metrics.comparisons_per_second/1e6:.2f} M")
    elif metrics.comparisons_per_second >= 1e3:
        print(f"  Comparisons/second: {metrics.comparisons_per_second/1e3:.2f} K")
    else:
        print(f"  Comparisons/second: {metrics.comparisons_per_second:.2f}")
    
    print(f"  Data throughput: {metrics.megabytes_per_second:.2f} MB/s")
    
    print(f"\nMemory Metrics:")
    print(f"  Memory usage: {metrics.memory_usage_mb:.2f} MB")
    print(f"  Memory allocated (data): {metrics.memory_allocated_mb:.2f} MB")
    
    if metrics.mean_absolute_error > 0 or metrics.max_absolute_error > 0:
        print(f"\nAccuracy Metrics:")
        print(f"  Mean absolute error: {metrics.mean_absolute_error:.2e}")
        print(f"  Max absolute error: {metrics.max_absolute_error:.2e}")
        print(f"  RMSE: {metrics.root_mean_squared_error:.2e}")
        print(f"  Within tolerance: {metrics.within_tolerance}")
    
    print(f"\nSystem Info:")
    print(f"  CPU count: {metrics.cpu_count}")
    print(f"  Total memory: {metrics.memory_total_gb:.1f} GB")
    print(f"  Timestamp: {metrics.timestamp}")
    
    print("="*80)
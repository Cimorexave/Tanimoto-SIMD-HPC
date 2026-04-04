#!/usr/bin/env python3
"""
Visualization and reporting tools for Tanimoto-SIMD benchmarks.
Generates charts, plots, and HTML reports from benchmark results.
"""
import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import visualization libraries
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.ticker import FuncFormatter
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Charts will not be generated.")
    print("Install with: pip install matplotlib")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available. Data analysis will be limited.")
    print("Install with: pip install pandas")

class BenchmarkVisualizer:
    """Creates visualizations from benchmark results."""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Color schemes
        self.colors = {
            '1024': '#1f77b4',  # Blue
            '2048': '#ff7f0e',  # Orange
            'synthetic': '#2ca02c',  # Green
            'synthetic_sample': '#d62728',  # Red
            'test': '#9467bd',  # Purple
        }
    
    def load_results(self, results_file: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load benchmark results from JSON file.
        
        Args:
            results_file: Path to results file (optional, will find latest)
            
        Returns:
            List of benchmark results
        """
        if results_file is None:
            # Find latest results file
            result_files = list(self.output_dir.glob("benchmark_results_*.json"))
            if not result_files:
                raise FileNotFoundError(f"No benchmark results found in {self.output_dir}")
            
            results_file = max(result_files, key=lambda p: p.stat().st_mtime)
        
        print(f"Loading results from: {results_file}")
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        print(f"Loaded {len(results)} benchmark results")
        return results
    
    def filter_results(self, results: List[Dict[str, Any]], 
                      filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Filter benchmark results.
        
        Args:
            results: List of benchmark results
            filters: Dictionary of filter criteria
            
        Returns:
            Filtered results
        """
        filtered = []
        
        for result in results:
            match = True
            for key, value in filters.items():
                if key not in result or result[key] != value:
                    match = False
                    break
            
            if match:
                filtered.append(result)
        
        return filtered
    
    def create_scaling_plot(self, results: List[Dict[str, Any]], 
                           output_file: Optional[str] = None):
        """
        Create scaling plot (throughput vs dataset size).
        
        Args:
            results: Benchmark results
            output_file: Output file path (optional)
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Cannot create plot: matplotlib not available")
            return
        
        # Filter for one_to_many results
        scaling_results = self.filter_results(results, {"operation": "one_to_many"})
        
        if not scaling_results:
            print("No scaling results found")
            return
        
        # Group by fingerprint size
        data_by_size = {}
        for result in scaling_results:
            fp_size = str(result.get("fp_size", "1024"))
            n_fp = result.get("n_fingerprints", 0)
            throughput = result.get("throughput_mean", 0)
            
            if fp_size not in data_by_size:
                data_by_size[fp_size] = {"sizes": [], "throughputs": []}
            
            data_by_size[fp_size]["sizes"].append(n_fp)
            data_by_size[fp_size]["throughputs"].append(throughput)
        
        # Create plot
        plt.figure(figsize=(10, 6))
        
        for fp_size, data in data_by_size.items():
            if not data["sizes"]:
                continue
            
            # Sort by size
            sorted_indices = np.argsort(data["sizes"])
            sizes = np.array(data["sizes"])[sorted_indices]
            throughputs = np.array(data["throughputs"])[sorted_indices]
            
            # Convert to millions if large
            if max(throughputs) > 1e6:
                throughputs = throughputs / 1e6
                throughput_unit = "M comparisons/s"
            elif max(throughputs) > 1e3:
                throughputs = throughputs / 1e3
                throughput_unit = "K comparisons/s"
            else:
                throughput_unit = "comparisons/s"
            
            color = self.colors.get(fp_size, '#1f77b4')
            plt.plot(sizes, throughputs, 'o-', label=f"{fp_size}-bit", color=color, 
                    linewidth=2, markersize=8)
        
        plt.xlabel("Number of Fingerprints", fontsize=12)
        plt.ylabel(f"Throughput ({throughput_unit})", fontsize=12)
        plt.title("Tanimoto-SIMD Scaling Performance", fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        
        # Format x-axis with commas for thousands
        plt.gca().xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x):,}'))
        
        plt.tight_layout()
        
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"scaling_plot_{timestamp}.png"
        
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Scaling plot saved to: {output_file}")
    
    def create_accuracy_plot(self, results: List[Dict[str, Any]],
                           output_file: Optional[str] = None):
        """
        Create accuracy plot (error distribution).
        
        Args:
            results: Benchmark results
            output_file: Output file path (optional)
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Cannot create plot: matplotlib not available")
            return
        
        # Filter for accuracy results
        accuracy_results = self.filter_results(results, {"operation": "accuracy"})
        
        if not accuracy_results:
            print("No accuracy results found")
            return
        
        # Create plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Error by fingerprint size
        fp_sizes = []
        mean_errors = []
        max_errors = []
        
        for result in accuracy_results:
            fp_sizes.append(str(result.get("fp_size", "1024")))
            mean_errors.append(result.get("mean_difference", 0))
            max_errors.append(result.get("max_difference", 0))
        
        x = np.arange(len(fp_sizes))
        width = 0.35
        
        axes[0].bar(x - width/2, mean_errors, width, label='Mean Error', color='#1f77b4')
        axes[0].bar(x + width/2, max_errors, width, label='Max Error', color='#ff7f0e')
        
        axes[0].set_xlabel("Fingerprint Size (bits)", fontsize=11)
        axes[0].set_ylabel("Absolute Error", fontsize=11)
        axes[0].set_title("Accuracy vs Fingerprint Size", fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(fp_sizes)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_yscale('log')
        
        # Plot 2: Error distribution (if we have raw error data)
        all_errors = []
        for result in accuracy_results:
            if "differences" in result:
                all_errors.extend(result["differences"])
        
        if all_errors:
            axes[1].hist(all_errors, bins=30, alpha=0.7, color='#2ca02c', edgecolor='black')
            axes[1].axvline(np.mean(all_errors), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(all_errors):.2e}')
            axes[1].set_xlabel("Absolute Error", fontsize=11)
            axes[1].set_ylabel("Frequency", fontsize=11)
            axes[1].set_title("Error Distribution", fontsize=12, fontweight='bold')
            axes[1].legend(fontsize=10)
            axes[1].grid(True, alpha=0.3)
            axes[1].set_xscale('log')
        else:
            axes[1].text(0.5, 0.5, "No raw error data available", 
                        ha='center', va='center', fontsize=12)
            axes[1].set_title("Error Distribution", fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"accuracy_plot_{timestamp}.png"
        
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Accuracy plot saved to: {output_file}")
    
    def create_operation_comparison_plot(self, results: List[Dict[str, Any]],
                                       output_file: Optional[str] = None):
        """
        Create comparison plot between different operations.
        
        Args:
            results: Benchmark results
            output_file: Output file path (optional)
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Cannot create plot: matplotlib not available")
            return
        
        # Group by operation
        operations = {}
        for result in results:
            if "error" in result:
                continue
            
            op = result.get("operation", "unknown")
            if op not in operations:
                operations[op] = []
            
            operations[op].append(result)
        
        # Remove accuracy from operations for this plot
        if "accuracy" in operations:
            del operations["accuracy"]
        
        if not operations:
            print("No operation results found")
            return
        
        # Create plot
        plt.figure(figsize=(10, 6))
        
        # Prepare data
        op_names = []
        throughputs = []
        errors = []
        
        for op_name, op_results in operations.items():
            # Calculate average throughput for this operation
            valid_throughputs = [r.get("throughput_mean", 0) for r in op_results 
                               if "throughput_mean" in r]
            
            if valid_throughputs:
                avg_throughput = np.mean(valid_throughputs)
                std_throughput = np.std(valid_throughputs)
                
                # Convert to appropriate unit
                if avg_throughput > 1e6:
                    avg_throughput /= 1e6
                    std_throughput /= 1e6
                    unit = "M"
                elif avg_throughput > 1e3:
                    avg_throughput /= 1e3
                    std_throughput /= 1e3
                    unit = "K"
                else:
                    unit = ""
                
                op_names.append(op_name.replace("_", " ").title())
                throughputs.append(avg_throughput)
                errors.append(std_throughput)
        
        # Create bar plot
        x = np.arange(len(op_names))
        colors = [self.colors.get(str(i), cm.tab20(i/len(op_names))) 
                 for i in range(len(op_names))]
        
        bars = plt.bar(x, throughputs, yerr=errors, capsize=5, color=colors, 
                      alpha=0.8, edgecolor='black')
        
        plt.xlabel("Operation", fontsize=12)
        plt.ylabel(f"Throughput ({unit}comparisons/s)", fontsize=12)
        plt.title("Operation Performance Comparison", fontsize=14, fontweight='bold')
        plt.xticks(x, op_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, throughput in zip(bars, throughputs):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{throughput:.1f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"operation_comparison_{timestamp}.png"
        
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Operation comparison plot saved to: {output_file}")
    
    def create_html_report(self, results: List[Dict[str, Any]],
                          output_file: Optional[str] = None):
        """
        Create HTML report from benchmark results.
        
        Args:
            results: Benchmark results
            output_file: Output file path (optional)
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"benchmark_report_{timestamp}.html"
        
        # Generate plots first
        scaling_plot = self.output_dir / "scaling_plot_latest.png"
        accuracy_plot = self.output_dir / "accuracy_plot_latest.png"
        operation_plot = self.output_dir / "operation_comparison_latest.png"
        
        self.create_scaling_plot(results, scaling_plot)
        self.create_accuracy_plot(results, accuracy_plot)
        self.create_operation_comparison_plot(results, operation_plot)
        
        # Calculate summary statistics
        summary_stats = self.calculate_summary_statistics(results)
        
        # Generate HTML
        html_content = self._generate_html_content(results, summary_stats, 
                                                 scaling_plot, accuracy_plot, 
                                                 operation_plot)
        
        # Save HTML file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML report saved to: {output_file}")
        return output_file
    
    def calculate_summary_statistics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate summary statistics from results."""
        stats = {
            "total_benchmarks": len(results),
            "operations": {},
            "datasets": {},
            "accuracy_passed": 0,
            "accuracy_failed": 0,
            "max_throughput": 0,
            "min_error": float('inf')
        }
        
        for result in results:
            if "error" in result:
                continue
            
            # Count by operation
            op = result.get("operation", "unknown")
            if op not in stats["operations"]:
                stats["operations"][op] = 0
            stats["operations"][op] += 1
            
            # Count by dataset
            dataset = result.get("dataset", "unknown")
            if dataset not in stats["datasets"]:
                stats["datasets"][dataset] = 0
            stats["datasets"][dataset] += 1
            
            # Track accuracy
            if op == "accuracy":
                if result.get("all_within_tolerance", False):
                    stats["accuracy_passed"] += 1
                else:
                    stats["accuracy_failed"] += 1
            
            # Track throughput
            if "throughput_mean" in result:
                stats["max_throughput"] = max(stats["max_throughput"], 
                                            result["throughput_mean"])
            
            # Track error
            if "mean_difference" in result:
                stats["min_error"] = min(stats["min_error"], 
                                       result["mean_difference"])
        
        if stats["min_error"] == float('inf'):
            stats["min_error"] = 0
        
        return stats
    
    def _generate_html_content(self, results: List[Dict[str, Any]],
                             stats: Dict[str, Any],
                             scaling_plot: Path, accuracy_plot: Path,
                             operation_plot: Path) -> str:
        """Generate HTML content for report."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Format throughput
        if stats["max_throughput"] > 1e6:
            max_throughput_str = f"{stats['max_throughput']/1e6:.1f} M comparisons/s"
        elif stats["max_throughput"] > 1e3:
            max_throughput_str = f"{stats['max_throughput']/1e3:.1f} K comparisons/s"
        else:
            max_throughput_str = f"{stats['max_throughput']:.1f} comparisons/s"
        
        # Generate operations list
        operations_list = ""
        for op, count in stats["operations"].items():
            operations_list += f"<li>{op}: {count} benchmarks</li>"
        
        # Generate datasets list
        datasets_list = ""
        for dataset, count in stats["datasets"].items():
            datasets_list += f"<li>{dataset}: {count} benchmarks</li>"
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Tanimoto-SIMD Benchmark Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #1a2980, #26d0ce);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .header h1 {{
            margin: 0;
            font-size: 2.5em;
        }}
        .header p {{
            margin: 10px 0 0;
            opacity: 0.9;
        }}
        .summary {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }}
        .summary h2 {{
            color: #1a2980;
            border-bottom: 2px solid #26d0ce;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .stat-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #26d0ce;
        }}
        .stat-card h3 {{
            margin: 0 0 10px;
            color: #1a2980;
            font-size: 1.1em;
        }}
        .stat-card p {{
            margin: 0;
            font-size: 1.8em;
            font-weight: bold;
            color: #333;
        }}
        .visualizations {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }}
        .visualizations h2 {{
            color: #1a2980;
            border-bottom: 2px solid #26d0ce;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .plot-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 25px;
            margin-top: 20px;
        }}
        .plot-container {{
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border: 1px solid #ddd;
        }}
        .plot-container p {{
            margin-top: 10px;
            font-style: italic;
            color: #666;
        }}
        .details {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }}
        .details h2 {{
            color: #1a2980;
            border-bottom: 2px solid #26d0ce;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
            border-top: 1px solid #ddd;
        }}
        .accuracy-status {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin-left: 10px;
        }}
        .accuracy-pass {{
            background-color: #d4edda;
            color: #155724;
        }}
        .accuracy-fail {{
            background-color: #f8d7da;
            color: #721c24;
        }}
        ul {{
            padding-left: 20px;
        }}
        li {{
            margin-bottom: 5px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Tanimoto-SIMD Benchmark Report</h1>
        <p>Generated on {timestamp}</p>
    </div>
    
    <div class="summary">
        <h2>Executive Summary</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <h3>Total Benchmarks</h3>
                <p>{stats["total_benchmarks"]}</p>
            </div>
            <div class="stat-card">
                <h3>Max Throughput</h3>
                <p>{max_throughput_str}</p>
            </div>
            <div class="stat-card">
                <h3>Accuracy Tests</h3>
                <p>{stats["accuracy_passed"]} passed, {stats["accuracy_failed"]} failed</p>
            </div>
            <div class="stat-card">
                <h3>Min Error</h3>
                <p>{stats["min_error"]:.2e}</p>
            </div>
        </div>
        
        <div style="margin-top: 25px;">
            <h3>Benchmark Distribution</h3>
            <div style="display: flex; gap: 30px; flex-wrap: wrap;">
                <div>
                    <h4>Operations:</h4>
                    <ul>{operations_list}</ul>
                </div>
                <div>
                    <h4>Datasets:</h4>
                    <ul>{datasets_list}</ul>
                </div>
            </div>
        </div>
    </div>
    
    <div class="visualizations">
        <h2>Performance Visualizations</h2>
        <div class="plot-grid">
            <div class="plot-container">
                <img src="{scaling_plot.name}" alt="Scaling Performance">
                <p>Figure 1: Scaling performance with different dataset sizes</p>
            </div>
            <div class="plot-container">
                <img src="{accuracy_plot.name}" alt="Accuracy Analysis">
                <p>Figure 2: Accuracy analysis vs reference implementation</p>
            </div>
            <div class="plot-container">
                <img src="{operation_plot.name}" alt="Operation Comparison">
                <p>Figure 3: Performance comparison between operations</p>
            </div>
        </div>
    </div>
    
    <div class="details">
        <h2>Detailed Results</h2>
        <p>Complete benchmark results are available in JSON format in the benchmark_results directory.</p>
        <p>To regenerate visualizations or run new benchmarks, use the provided Python scripts:</p>
        <ul>
            <li><code>real_data_benchmark.py</code> - Run comprehensive benchmarks</li>
            <li><code>visualization.py</code> - Generate charts and reports</li>
            <li><code>benchmark_utils.py</code> - Utility functions for benchmarking</li>
        </ul>
    </div>
    
    <div class="footer">
        <p>Tanimoto-SIMD Benchmark Suite | Generated with Python</p>
        <p>For more information, see the project documentation.</p>
    </div>
</body>
</html>"""
        
        return html
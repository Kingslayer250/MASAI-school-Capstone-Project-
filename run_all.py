"""
==============================================================================
FLIPKART ORDER INTELLIGENCE & SUPPORT SYSTEM — MASTER RUNNER
==============================================================================
This script runs all three parts of the capstone project in sequence:
  Part 1: Return Risk Prediction (ML Pipeline)
  Part 2: Product Image Classification (Transfer Learning)
  Part 3: LangGraph-Based Intelligent Agent System

Usage:
    python run_all.py          # Run all parts
    python run_all.py --part1  # Run only Part 1
    python run_all.py --part2  # Run only Part 2
    python run_all.py --part3  # Run only Part 3
==============================================================================
"""

import os
import sys
import time

def print_banner():
    """Print the project banner."""
    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║                                                                    ║")
    print("║   🛒  FLIPKART ORDER INTELLIGENCE & SUPPORT SYSTEM                 ║")
    print("║       ─────────────────────────────────────────────                 ║")
    print("║       Final Capstone Project                                       ║")
    print("║                                                                    ║")
    print("║   Part 1: Return Risk Prediction (ML Pipeline)                     ║")
    print("║   Part 2: Product Image Classification (Transfer Learning)         ║")
    print("║   Part 3: LangGraph Intelligent Agent System                       ║")
    print("║                                                                    ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print()


def run_part(part_num: int):
    """Run a specific part of the project."""
    if part_num == 1:
        from part1_return_risk_prediction import run_part1
        return run_part1()
    elif part_num == 2:
        from part2_image_classification import run_part2
        return run_part2()
    elif part_num == 3:
        from part3 import run_part3
        return run_part3()


def main():
    """Main execution function."""
    print_banner()

    # Determine which parts to run
    args = sys.argv[1:]
    parts_to_run = []

    if "--part1" in args:
        parts_to_run.append(1)
    if "--part2" in args:
        parts_to_run.append(2)
    if "--part3" in args:
        parts_to_run.append(3)

    # Default: run all parts
    if not parts_to_run:
        parts_to_run = [1, 2, 3]

    part_names = {
        1: "Return Risk Prediction",
        2: "Product Image Classification",
        3: "LangGraph Intelligent Agent"
    }

    total_start = time.time()

    for part_num in parts_to_run:
        print(f"\n{'▓' * 70}")
        print(f"▓  STARTING PART {part_num}: {part_names[part_num].upper()}")
        print(f"{'▓' * 70}")

        part_start = time.time()
        try:
            result = run_part(part_num)
            elapsed = time.time() - part_start
            print(f"\n   ⏱️  Part {part_num} completed in {elapsed:.1f} seconds.")
        except Exception as e:
            elapsed = time.time() - part_start
            print(f"\n   ❌ Part {part_num} failed after {elapsed:.1f} seconds: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_start

    # ── Final Summary ──
    print(f"\n{'═' * 70}")
    print(f"  CAPSTONE PROJECT — COMPLETE")
    print(f"{'═' * 70}")
    print(f"\n   ⏱️  Total execution time: {total_elapsed:.1f} seconds")

    # List generated artifacts
    artifacts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

    if os.path.exists(artifacts_dir):
        files = os.listdir(artifacts_dir)
        if files:
            print(f"\n   📦 Generated Artifacts:")
            for f in files:
                size = os.path.getsize(os.path.join(artifacts_dir, f))
                print(f"      • artifacts/{f} ({size/1024:.1f} KB)")

    if os.path.exists(plots_dir):
        files = os.listdir(plots_dir)
        if files:
            print(f"\n   📊 Generated Plots:")
            for f in files:
                print(f"      • plots/{f}")

    print(f"\n   ✅ All done! The Flipkart Order Intelligence System is ready.")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Entrypoint script for running the hybrid matching system from the CLI
from backend.services.run_hybrid_matching import run_optimized_hybrid_matching

if __name__ == "__main__":
    run_optimized_hybrid_matching()

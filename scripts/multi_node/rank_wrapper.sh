#!/bin/bash
# mpirun launches all ranks with identical argv, but train_gpt2cu's TCP/FS init
# methods read process_rank from the `-pr` CLI flag. mpirun sets each rank's
# OMPI_COMM_WORLD_RANK env var; this wrapper forwards it as `-pr`.
exec /home/mpiuser/llm.c/train_gpt2cu -pr "${OMPI_COMM_WORLD_RANK:-0}" "$@"

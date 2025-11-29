#!/bin/bash

#############################################
#  RUN ALL RL EXPERIMENT NOTEBOOKS SEQUENTIALLY
#  Using: conda + papermill + logs + safety checks
#############################################

### CONFIG ###
CONDA_ENV="rl-homework"
NOTEBOOK_DIR="."
OUTPUT_DIR="executed_notebooks"
LOG_DIR="logs"
#############################################

# Colors
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
BLUE="\033[1;34m"
RESET="\033[0m"

echo -e "${BLUE}=== RL EXPERIMENT RUNNER STARTING ===${RESET}"

### Ensure directories exist ###
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

### Check conda availability ###
if ! command -v conda &> /dev/null; then
    echo -e "${RED}[ERROR] conda not found. Make sure it's installed and in PATH.${RESET}"
    exit 1
fi

### Activate conda ###
source ~/miniconda3/etc/profile.d/conda.sh

echo -e "${YELLOW}Activating environment: $CONDA_ENV${RESET}"
if ! conda activate "$CONDA_ENV"; then
    echo -e "${RED}[ERROR] Failed to activate conda environment '$CONDA_ENV'.${RESET}"
    exit 1
fi

### Ensure papermill is installed ###
pip install --quiet papermill

### Optional: GPU check ###
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader)${RESET}"
else
    echo -e "${YELLOW}WARNING: No GPU found (nvidia-smi missing).${RESET}"
fi

### Collect notebooks ###
NOTEBOOKS=($(ls experiment_*.ipynb 2>/dev/null | sort))

if [ ${#NOTEBOOKS[@]} -eq 0 ]; then
    echo -e "${RED}[ERROR] No experiment_*.ipynb notebooks found.${RESET}"
    exit 1
fi

echo -e "${BLUE}Found ${#NOTEBOOKS[@]} notebooks to run.${RESET}"

### Run notebooks sequentially ###
COMPLETED=0
FAILED=0

for nb in "${NOTEBOOKS[@]}"; do
    BASENAME="${nb%.ipynb}"
    TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

    OUT="$OUTPUT_DIR/${BASENAME}_exec_$TIMESTAMP.ipynb"
    LOG="$LOG_DIR/${BASENAME}_$TIMESTAMP.log"

    echo -e "${YELLOW}→ Running $nb ...${RESET}"

    # Execute with papermill
    if papermill "$nb" "$OUT" > "$LOG" 2>&1; then
        echo -e "${GREEN}✓ Finished $nb${RESET}  Output → $OUT"
        ((COMPLETED++))
    else
        echo -e "${RED}✗ Failed: $nb${RESET}  See log → $LOG"
        ((FAILED++))
    fi

done

### Summary ###
echo -e "${BLUE}\n===== SUMMARY =====${RESET}"
echo -e "${GREEN}Completed: $COMPLETED${RESET}"
echo -e "${RED}Failed:    $FAILED${RESET}"
echo -e "${BLUE}Logs saved in: $LOG_DIR${RESET}"
echo -e "${BLUE}Executed notebooks in: $OUTPUT_DIR${RESET}"

### Deactivate ###
conda deactivate
echo -e "${GREEN}All done.${RESET}"

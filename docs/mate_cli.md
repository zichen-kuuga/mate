# MATE CLI

MATE CLI provides command-line tools for managing MATE (MUSA AI Tensor Engine) configuration, debugging, and diagnostics.

## Installation

The CLI is installed with the MATE package. After installation, you can use the `mate` command:

```bash
pip install mate
mate --help
```

## Command Overview

```
mate show-config        # Display configuration and system information
mate env                # Display environment variables
mate check              # Check installation and environment
mate replay --dir DIR   # Replay Level 10 API calls
mate list-dumps DIR     # List dump directories
```

## Command Details

### show-config

Display MATE configuration and system information:

```bash
# Standard output
mate show-config

# JSON format output
mate show-config --json
```

Output includes:
- MATE version
- Python and PyTorch versions
- MUSA device information (GPU count, model)
- AOT precompiled library status
- Related dependency package versions

### env

Display MATE-related environment variables and their current values:

```bash
mate env
```

Related environment variables:
- `MATE_LOGLEVEL` - Log level (0, 1, 3, 5, 10)
- `MATE_LOGDEST` - Log output destination
- `MATE_DUMP_DIR` - Level 10 dump directory
- `MATE_DUMP_MAX_SIZE_GB` - Dump total size limit
- `MATE_DUMP_MAX_COUNT` - Dump count limit
- `MATE_DUMP_SAFETENSORS` - Use safetensors format
- `MATE_DUMP_INCLUDE` / `MATE_DUMP_EXCLUDE` - Include/exclude patterns

### check

Check MATE installation and environment configuration:

```bash
mate check
```

Verification items:
- Python version (>=3.9)
- PyTorch installation
- torch_musa and MUSA availability
- MATE package and version
- AOT precompiled libraries

### replay

Replay API calls captured from Level 10 logging:

```bash
# Replay a single dump
mate replay --dir mate_dumps/20260310_xxxx_call0001

# Replay an entire session
mate replay --dir mate_dumps/

# Only load dump info, do not execute
mate replay --dir dumps/ --no-run

# Do not compare outputs
mate replay --dir dumps/ --no-compare

# Use CPU device
mate replay --dir dumps/ --device cpu

# Verbose output
mate replay --dir dumps/ --verbose
```

### list-dumps

List all Level 10 dumps in the specified directory:

```bash
# Brief list
mate list-dumps mate_dumps/

# Detailed information
mate list-dumps mate_dumps/ --details
```

## Usage Examples

### Scenario 1: Debugging API Calls

```bash
# 1. Enable Level 10 logging
export MATE_LOGLEVEL=10
export MATE_DUMP_DIR=./debug_dumps

# 2. Run your program
python your_script.py

# 3. View generated dumps
mate list-dumps ./debug_dumps

# 4. Replay specific call for debugging
mate replay --dir ./debug_dumps/20260310_xxxx_call0001 --verbose
```

### Scenario 2: Verify Installation

```bash
# Check if MATE is properly installed
mate check

# View detailed configuration
mate show-config

# Check environment variable settings
mate env
```

### Scenario 3: Batch Verify Dumps

```bash
# Replay all dumps in directory and check if outputs match
mate replay --dir ./test_dumps/

# Example output:
# [1] ragged_moe_gemm_16bit: ✅ Passed
# [2] masked_moe_gemm_16bit: ✅ Passed
# [3] bmm_fp8: ⚠️  Mismatch
#
# Summary: 2 passed, 1 failed
```

## Exit Codes

- `0` - Success
- `1` - Failure (validation error, replay mismatch, etc.)

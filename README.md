# MUSA AI Tensor Engine

MATE(**M**USA **A**I **T**ensor **E**ngine) is a centralized library for Generative AI.

## Installation

### Requirements

MUSA Toolkits: **4.3.6** or later

TorchMUSA: 2.7 or later

Architecutre: Pinghu(MP31)


### Build MATE From Source

```bash
git clone https://github.com/MooreThreads/mate.git --recursive
cd mate
bash build.sh
```


## Build Docs

**After installing mate**, run the following commands:

```bash
pip install sphinx furo
cd mate/docs
make html
```

## MATE CLI

MATE provides a command-line interface for configuration, debugging and diagnostics:

```bash
# Check installation and environment
mate check

# Display configuration
mate show-config

# Show environment variables
mate env

# Replay API calls from Level 10 dumps
mate replay --dir mate_dumps/

# List all dumps
mate list-dumps mate_dumps/
```

See [docs/mate_cli.md](docs/mate_cli.md) for detailed CLI documentation.

## Acknowledgement

Mate is inspired by [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [cutlass](https://github.com/NVIDIA/cutlass), [FlashMLA](https://github.com/deepseek-ai/FlashMLA) and [DeepGemm](https://github.com/deepseek-ai/DeepGEMM) projects.

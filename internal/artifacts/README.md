# Internal image artifacts

Private archives should normally remain outside the checkout and be selected
explicitly, for example:

```bash
MATE_INTERNAL_ARTIFACTS="$HOME/internal_artifact" make -C internal build
```

This ignored directory remains available as an optional staging location. If
used, point `MATE_INTERNAL_ARTIFACTS` at it and provide:

- `mtcc-x86_64-linux-gnu-ubuntu.tar.gz`
- `musa_asm.tar.gz`

They are passed to BuildKit as the read-only `internal_artifacts` named
context. Archive contents are never copied into the public image build context
and all files except this README are ignored by Git.

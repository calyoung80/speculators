# Ascend 910B deployment helpers

- `sitecustomize.py`: optional vLLM-Ascend compatibility shim (topk_softmax,
  global patch loading). Copy it into the container's `site-packages` only if
  the image's vLLM-Ascend build needs it.
- `create_container.sh` / `_env_setup.sh`: example container setup used during
  earlier DSpark/Mooncake smoke runs. Adjust image, mount paths, and
  `PYTHONPATH` to your cluster before use.

Training commands and the file/Mooncake producer commands are in
`examples/train/ascend910b/README.md`. The integration branch no longer ships
archived patch bundles or hardcoded Qwen3.6 startup scripts.

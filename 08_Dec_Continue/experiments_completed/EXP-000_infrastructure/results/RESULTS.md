# EXP-000 results — staging inventory and provisioning

## R2 dataset objects (manifest-verified)

| Key | Bytes | SHA-256 | Upload UTC |
|---|---:|---|---|
| `datasets/digemo/iemocap_multi_features.pkl` | 191,613,263 | `346a1db2…f385a3` | 2026-12-06T00:04:55Z |
| `datasets/digemo/meld_multi_features.pkl` | 282,181,201 | `f14e99c0…898243` | 2026-12-06T00:06:06Z |
| `datasets/amb-dsgdn/iemocap_multimodal_features.pkl` | 192,602,961 | `368c20fa…cbcbe2` | 2026-12-06T00:06:55Z |
| `datasets/amb-dsgdn/meld_multimodal_features.pkl` | 283,679,115 | `7ad660eb…55af2` | 2026-12-06T00:08:05Z |
| `datasets/evograph-former/iemocap_encoded_data.pkl` | 92,311,267 | `e70d5cd8…234e1d` | 2026-12-06T00:08:29Z |
| `datasets/evograph-former/meld_encoded_data.pkl` | 80,806,142 | `c77566df…f7f13` | 2026-12-06T00:08:50Z |

Total: 6 objects, 1,123,134,349 bytes.

## Upload throughput (2026-12-06)

| Metric | Value |
|---|---:|
| 5 MB probe | 18.0 Mbps / 2.26 MB/s |
| Sustained multipart upload | 3.78 MB/s |
| Total wall time | 283.5 s |
| Multipart config | 16 MB parts, max concurrency 4 |

Note: the small probe underestimates sustained throughput ~1.7×.

## Colab parallel provisioning smoke (2026-12-06)

| Session | GPU | Result |
|---|---|---|
| l4-parallel-1 | L4 | PASS — 22.03 GB, torch 2.11.0+cu128, matmul OK |
| l4-parallel-2 | L4 | PASS — same |
| t4-parallel-1 | T4 | PASS — 14.56 GB, matmul OK |
| t4-parallel-2 | T4 | FAIL — `RuntimeError: Connection was lost.` before output |

Environment reference (from `skills/colab_skills/test_scripts/`): L4 22.03 GB,
T4 14.56 GB, CUDA 12.8, PyTorch 2.11.0+cu128.

## Capacity behaviour observed during exp1/exp2 (operational, not a result)

| Symptom | Handling |
|---|---|
| `POST /tun/m/assign` 503 retries → `ColabRequestError` | capacity; retry or switch accelerator; L4 succeeds most often |
| A100 and A100+`--high-mem` refused repeatedly | use L4 |
| Server-side orphan assignments still billed | `exp1_smokeTest/release_orphans.py` |
| Second concurrent `colab exec` kills the kernel | serialise all exec calls |

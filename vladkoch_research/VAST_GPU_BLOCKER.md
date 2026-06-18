# Vast 5090 — CUDA wedge (torch can't init; nvidia-smi healthy)

**Status:** BLOCKING. GPU unusable for compute. Diagnosed 2026-06-18 ~12:00 local.
**Instance:** vast.ai, `ssh -p 19315 -i ~/.ssh/vast_key root@175.155.64.245`, repo `/workspace/orbit`, venv `/venv/main`.
**One-line:** driver-level `cuInit()` returns **999 (CUDA_ERROR_UNKNOWN)** even though `nvidia-smi` sees the card. A plain **reboot did NOT fix it** (Dmitrii rebooted ~08:40, still broken).

---

## Symptom
```
torch 2.12.0+cu130
torch.cuda.is_available()  -> False
torch.cuda.device_count()  -> 1          # sees the device node, but...
torch.zeros(3).cuda()      -> RuntimeError: CUDA unknown error ... Setting the available devices to be zero.
```
The overnight BC "GPU" runs silently fell back to **`dev=cpu`** because of this — wasted compute.

## Diagnostics already run (on the instance)
| check | result | meaning |
|---|---|---|
| `nvidia-smi` | OK: **RTX 5090, driver 595.71.05**, 0% util, 15 MiB used, idle | card visible at SMI layer |
| `nvidia-smi -L` | `GPU 0: RTX 5090 (UUID GPU-83d8866d-7e1b-0f0a-7f50-d183276e0f94)` | enumerated |
| `ls /dev/nvidia*` | all nodes present: `nvidia0..4, nvidiactl, nvidia-modeset, nvidia-uvm (maj 511), nvidia-uvm-tools` | device nodes OK |
| `grep nvidia-uvm /proc/devices` | `511 nvidia-uvm` | **matches** node major 511 → NOT a uvm-major mismatch |
| **`python -c "import ctypes; ctypes.CDLL('libcuda.so.1').cuInit(0)"`** | **returns `999`** | **driver-level failure, NOT a torch bug** |
| forward-compat libs `LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat` | still fails | compat path doesn't help |
| `nvidia-smi --gpu-reset -i 0` | **HANGS** (>2 min, killed) | in-container GPU reset not possible |
| `nvidia-modprobe -u -c=0` | `command not found` | can't (re)create uvm from container |
| after the cuInit attempt, a later `nvidia-smi` | also **hung** | GPU/driver context is wedged |

## Two smoking guns in the container env
1. **`NVIDIA_VISIBLE_DEVICES=void`** — tells the nvidia-container-runtime to expose **no** GPU compute. (SMI still works because the device nodes were already mounted.)
2. **Driver 595.71.05 is OUTSIDE the image's `NVIDIA_REQUIRE_CUDA` allowed bands.** The image only whitelists discrete driver bands: `...565-566, 570-571, 575-576`. **595 is in none of them**, so the container toolkit's version gate fails → it refuses to inject GPU compute → `void`.

## Root cause (most likely)
The nvidia-container-runtime **did not inject GPU compute on this boot** because the host driver (595, very new) fails the image's `NVIDIA_REQUIRE_CUDA<576` check, leaving `NVIDIA_VISIBLE_DEVICES=void`. Compounded by a possibly-wedged GPU context from the earlier OOM (so even raw `cuInit`=999 and `gpu-reset` hangs). **A reboot restarts the OS but reuses the same bad container/GPU state — which is why it didn't help.**

---

## Fixes to try (ranked) — for whoever manages the instance
1. **Full STOP → START (not reboot).** On vast, *Stop* then *Start* re-creates the container and re-runs GPU injection (boot.d). This is the single most likely fix; reboot ≠ stop/start.
2. **Bypass the driver version gate**, then stop/start: set container env **`NVIDIA_DISABLE_REQUIRE=1`** (and/or `NVIDIA_VISIBLE_DEVICES=all`) via vast's *Edit → environment variables* / on-start. This makes the toolkit inject the GPU despite driver 595 being outside the whitelisted bands.
3. **If still broken → the host driver 595 / GPU is the problem.** Destroy and **re-rent on a host with driver 570 or 575** (those ARE inside the image's bands), or open a vast support ticket to reset/repair the machine. Driver 595.71.05 is bleeding-edge and likely the culprit.

## Verify after the fix (must both pass)
```bash
ssh -p 19315 -i ~/.ssh/vast_key root@175.155.64.245 \
 '/venv/main/bin/python -c "import ctypes,torch; print(\"cuInit\", ctypes.CDLL(\"libcuda.so.1\").cuInit(0)); print(\"torch_cuda\", torch.cuda.is_available())"'
# WANT:  cuInit 0   AND   torch_cuda True
```

## Search terms (for finding a solution online)
- `CUDA unknown error 999 cuInit nvidia-smi works docker`
- `NVIDIA_VISIBLE_DEVICES=void vast.ai gpu not visible torch`
- `NVIDIA_REQUIRE_CUDA driver version mismatch container NVIDIA_DISABLE_REQUIRE`
- `cuInit returned 999 after reboot fix without host access`
- vast.ai docs: difference between **Reboot** and **Stop/Start**

## What I'm doing meanwhile (so nothing idles)
Card is wedged → I can't make it work, but I'm NOT waiting:
- All GPU-bound work (PairPose architecture, RL KL-floor fix, diverse-pool gate) is being **coded + validated on the local RTX 3060**, so the moment the 5090 is back the launch is turnkey.
- The **validation-metric fix** (diverse-pool gate, replaces the misleading producer-mirror gate) needs no GPU and is the highest-value unblock right now.

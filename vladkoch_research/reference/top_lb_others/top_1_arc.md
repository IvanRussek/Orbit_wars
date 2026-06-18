

MindsAI, Tufa Labs

2025 ARC Solution

Team: Jack Cole, Dries Smit, Isaiah Pressman, Mohamed Osman, Michael Hodel

Methods: TTFT, AIRV, Model Ensembling, Mini Grid LR Search, Tokenizer Dropout, Focal Loss

!cp -r /kaggle/input/arc2025-solution-code/src ./

import os, json, pathlib
# ===============================
# Environment configuration
# ===============================
os.environ['TEST_MODE'] = os.getenv('TEST_MODE', 'false')
os.environ['DETECT_TEST_MODE_ID'] = os.getenv('DETECT_TEST_MODE_ID', 'true') # detect so that the public side can finish faster

os.environ['TOTAL_TIME_HOURS'] = os.getenv("TOTAL_TIME_HOURS","12") 
# os.environ['TOTAL_TIME_MINUTES'] = os.getenv("TOTAL_TIME_MINUTES","10")
# os.environ['TEST_MODE_NUM_TASKS'] = os.getenv('TEST_MODE_NUM_TASKS', '120')
# os.environ['TEST_MODE_TTT_ITEMS'] = os.getenv('TEST_MODE_TTT_ITEMS',  '3000')
# os.environ['TEST_MODE_INFERENCE_ITEMS'] = os.getenv('TEST_MODE_INFERENCE_ITEMS', '1000')

# for submission:
os.environ['TEST_MODE_NUM_TASKS'] = os.getenv('TEST_MODE_NUM_TASKS', '20')
os.environ['TEST_MODE_TTT_ITEMS'] = os.getenv('TEST_MODE_TTT_ITEMS',  '60')
os.environ['TEST_MODE_INFERENCE_ITEMS'] = os.getenv('TEST_MODE_INFERENCE_ITEMS', '60')

os.environ['GLOBAL_TTT_ENABLED'] = os.getenv('GLOBAL_TTT_ENABLED', 'true')
os.environ['USE_TPU'] = os.getenv('USE_TPU', 'false')
# Options: adamw, muon, adafactor.
os.environ['ARC_TORCH_OPTIMIZER'] = os.getenv('ARC_TORCH_OPTIMIZER', 'adamw')

os.environ['SAVE_STEPS'] = os.getenv('SAVE_STEPS', '2000')
os.environ['GLOBAL_TTT_SAMPLES'] = os.getenv('GLOBAL_TTT_SAMPLES', '40000')
os.environ['GLOBAL_INF_SAMPLES'] = os.getenv('GLOBAL_INF_SAMPLES', '10000')
os.environ['SE'] = os.getenv('SE', '1')  # self-ensemble count
os.environ['PRESERVE_FINETUNED_MODEL'] = os.getenv('PRESERVE_FINETUNED_MODEL', 'false')
# use with models that encode numbers separately
os.environ['SYMBOL_ENCODING_ENABLED'] = os.getenv('SYMBOL_ENCODING_ENABLED', 'false')
os.environ['SYMBOL_ENCODING_SCHEME'] = os.getenv('SYMBOL_ENCODING_SCHEME', 'letters')

# os.environ['USE_TPU'] = os.getenv('USE_TPU', 'true')

# SET TEST DATASET HERE
# ARC 1.5 Test set was created by Michael Hodel
# os.environ['ARC_DATA_PATH'] = '/kaggle/input/arc-1-5-json/challenges.json'
# os.environ['ARC_DATA_PATH'] = '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json'
os.environ['ARC_DATA_PATH'] = '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'

# for codet5_large, pin to version 70
os.environ['MODEL_CONFIG_MODULES'] = 'codet5_large,codet5_large_v3'
# os.environ['MODEL_CONFIG_MODULES'] = 'codet5_large'

# Show effective config summary
from src.modules import config
print('TEST_MODE:', config.TEST_MODE)
print('NUM_TASKS:', config.TEST_MODE_NUM_TASKS)
print('TTT_ITEMS:', config.TEST_MODE_TTT_ITEMS)
print('INFER_ITEMS:', config.TEST_MODE_INFERENCE_ITEMS)
print('DATA_PATH:', config.DATA_PATH)
print('MODEL_PATHS:', config.MODEL_PATHS)
# print('MODEL_CONFIG_MODULES:', config.MODEL_CONFIG_MODULES)

TEST_MODE: False
NUM_TASKS: 20
TTT_ITEMS: 60
INFER_ITEMS: 60
DATA_PATH: /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json
MODEL_PATHS: ['/kaggle/input/codet5-large', '/kaggle/input/codet5-large-v3']

# Run main pipeline
from src import main
main.main()

======================================================================
ARC Prize 2025 Solution - MindsAI Team
Author: Jack Cole
======================================================================
🌍 Environment: Kaggle
  - GPUs: GPU 0: NVIDIA L4 (UUID: GPU-681deb8c-2b4d-d41c-4065-82d2ee6c6cd4)
GPU 1: NVIDIA L4 (UUID: GPU-370c068f-652a-c596-000e-ff553e3926d8)
GPU 2: NVIDIA L4 (UUID: GPU-25aceb4a-f559-df33-bd0b-4405d0ddc7da)
GPU 3: NVIDIA L4 (UUID: GPU-1971d667-7b89-ff6e-3c86-18615ef4fd7d)
  - Working directory: /kaggle/working

📦 Copying code from dataset: /kaggle/input/arc2025-solution-code
  ✓ Copied file: requirements.txt
  ✓ Copied file: README.md
  ✓ Copied file: .gitignore
  ✓ Copied directory: src/ (97 files)
📋 Setup complete: 4/4 items from dataset
✓ Added src path: /kaggle/working/src
✓ Main script found: /kaggle/working/src/main.py
✓ Modules directory found with 33 Python files

📁 Working directory contents:
  📄 .gitignore
  📄 README.md
  📄 __notebook__.ipynb
  📄 requirements.txt
  📂 session_logs/ (3 files)
  📂 src/ (97 files)
🎯 Starting: ARC_1104_0022_PROD_Mixed_challenges_TTT | 🆔 Run ID: run_20251104_002312_e3b02fed
🌍 Applied environment DATA_PATH: /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json
🧪 TEST_MODE enabled (found task 00576224 in /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json)
TEST_MODE: Loading all challenges for submission, subset for processing...
Loading data from /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json...
Data loading complete. 259 tasks processed from 240 challenges.
Loading data from /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json...
Limiting to 20 randomly sampled challenges from 240 available.
Data loading complete. 21 tasks processed from 20 challenges.
Creating initial submission file...
Saving submission with 240 challenge IDs to submission.json...
Submission saved successfully.
🔍 Debug: SCALING_ENABLED=False (type: <class 'bool'>)
🔍 Debug: SCALING_ENABLED env var='NOT_SET'
⚠️ Scaling disabled: SCALING_ENABLED=False
Starting main loop with 2 model(s). Total tasks loaded: 21. Test mode: True.
🔍 Debug: model_scaling_enabled=False, SCALING_ENABLED=False, scaling_settings={}
🔍 Debug: scaling_collector is None

======================================================================
🚀 ARC_1104_0022_PROD_Mixed_challenges_TTT
📍 Model 1/2: codet5-large
 Type: SEQ2SEQ
 Architecture: Standard
 TTT: True, AIRV: True, Self-Ensemble Runs: 1
 Model Averaging: False
 Ensemble: Self=True, Model=True, RunTrack=True
 Max Input/Target: 2900, 600
======================================================================

📝 Standard Mode: 1 combined TTT+Inference run(s)
  Symbol Encoding: DISABLED
Generating TTT dataset (target: 60 items)...

TTT Generation: 100%|██████████| 60/60 [00:00<00:00, 585.60item/s]

Generating inference dataset (Configured AIRV target: 60) for 21 tasks...
  AIRV (Augmentation pipeline) enabled for this model: True
  AIRV enabled: Generating augmented inference data (target: 60 augmentations)...
  Augmentation distribution: 2 base augs per task

AIRV Augmentation Generation: 100%|██████████| 60/60 [00:00<00:00, 551.11aug/s]

Generated 60 total AIRV augmentations (target was 60)
Generated 60 TTT items and 60 inference items (prompts).
TTT Token Filtering: 60 generated, 0 filtered (prompt), 0 filtered (answer)
TTT Final: 60/60 items kept (100.0%)
Inference Token Filtering: 60 generated, 0 filtered (prompt)
Inference Final: 60/60 items kept (100.0%)
Starting TTT with 60 examples…
  • Checkpoint interval: every 1 step(s) (SAVE_STEPS=2000)
⚙️  Mini LR grid limiting TTFT dataset to 800 example(s) (actual: 60)
⚙️  Mini LR grid will maximize metric 'accuracy_pct_max' (fallback order preserved).
⚙️  Mini LR grid limiting each trial to 15 training step(s)
⚙️  Mini LR grid search evaluating 5 learning rate(s)...
   • Trial 1/5: learning_rate=2e-06
Detected seq2seq: /kaggle/input/codet5-large
Launching training on 4 process(es) for codet5-large...

[W1104 00:23:23.678231760 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:23:31.680993531 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762215818.679494     167 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762215818.679489     168 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762215818.679482     166 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762215818.679471     165 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762215818.749854     166 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
E0000 00:00:1762215818.749866     167 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
E0000 00:00:1762215818.749866     168 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
E0000 00:00:1762215818.749897     165 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
Enabling periodic checkpoints every 1 steps.
LOSS_SETTINGS: variant=focal label_smoothing=0.0 focal_gamma=1.5 focal_alpha=0.5 eos_weight=1.2 pos_scheme=none pos_max=1.0
Loading model from /kaggle/input/codet5-large...
Enabling periodic checkpoints every 1 steps.
LOSS_SETTINGS: variant=focal label_smoothing=0.0 focal_gamma=1.5 focal_alpha=0.5 eos_weight=1.2 pos_scheme=none pos_max=1.0
Loading model from /kaggle/input/codet5-large...
Enabling periodic checkpoints every 1 steps.
LOSS_SETTINGS: variant=focal label_smoothing=0.0 focal_gamma=1.5 focal_alpha=0.5 eos_weight=1.2 pos_scheme=none pos_max=1.0
Loading model from /kaggle/input/codet5-large...
Enabling periodic checkpoints every 1 steps.
LOSS_SETTINGS: variant=focal label_smoothing=0.0 focal_gamma=1.5 focal_alpha=0.5 eos_weight=1.2 pos_scheme=none pos_max=1.0
Loading model from /kaggle/input/codet5-large...
Disabled use_cache for training.Disabled use_cache for training.Disabled use_cache for training.Disabled use_cache for training.



Tokenizer dropout: using deterministic label tokenizer.
Tokenizer dropout: using deterministic label tokenizer.
Tokenizer dropout: using deterministic label tokenizer.
Tokenizer dropout: using deterministic label tokenizer.
Tokenizer pad_id=0 eos_id=1
Decoder start id: 0
Tokenizer pad_id=0 eos_id=1
Decoder start id: 0
Tokenizer pad_id=0 eos_id=1
Decoder start id: 0
[Rank 1] Enabled non-reentrant gradient checkpointing.
[Rank 2] Enabled non-reentrant gradient checkpointing.
[Rank 0] Enabled non-reentrant gradient checkpointing.
Train=60 Eval=0
Train=60 Eval=0
Train=60 Eval=0
 🔧 Refine prompts in train: none of 60.
 🔧 Refine prompts in train: none of 60.
 🔧 Refine prompts in train: none of 60.
Tokenizer pad_id=0 eos_id=1
Decoder start id: 0
[Rank 3] Enabled non-reentrant gradient checkpointing.
Train=60 Eval=0
 🔧 Refine prompts in train: none of 60.

Preprocess Train:   0%|          | 0/60 [00:00<?, ? examples/s]
Preprocess Train:   0%|          | 0/60 [00:00<?, ? examples/s]
Preprocess Train:   0%|          | 0/60 [00:00<?, ? examples/s]
Preprocess Train:   0%|          | 0/60 [00:00<?, ? examples/s]
Preprocess Train: 100%|██████████| 60/60 [00:00<00:00, 1105.05 examples/s]

Preprocess Train: 100%|██████████| 60/60 [00:00<00:00, 1099.95 examples/s]

Preprocess Train: 100%|██████████| 60/60 [00:00<00:00, 1085.79 examples/s]

Preprocess Train: 100%|██████████| 60/60 [00:00<00:00, 1492.92 examples/s]
[W1104 00:24:32.971490227 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:32.971523625 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:32.971575893 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:32.973332395 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:40.973404212 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:48.975170970 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:24:56.978098851 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
[W1104 00:25:04.980280884 socket.cpp:204] [c10d] The hostname of the client socket cannot be retrieved. err=-3
ca0ad5bba9e2:165:165 [0] NCCL INFO Bootstrap : Using eth0:172.19.2.2<0>
ca0ad5bba9e2:165:165 [0] NCCL INFO NET/Plugin: No plugin found (libnccl-net.so)
ca0ad5bba9e2:165:165 [0] NCCL INFO NET/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-net.so
ca0ad5bba9e2:165:165 [0] NCCL INFO NET/Plugin: Using internal network plugin.
ca0ad5bba9e2:165:165 [0] NCCL INFO cudaDriverVersion 12060
NCCL version 2.21.5+cuda12.4
ca0ad5bba9e2:165:165 [0] NCCL INFO Comm config Blocking set to 1
ca0ad5bba9e2:166:166 [1] NCCL INFO cudaDriverVersion 12060
ca0ad5bba9e2:166:166 [1] NCCL INFO Bootstrap : Using eth0:172.19.2.2<0>
ca0ad5bba9e2:168:168 [3] NCCL INFO cudaDriverVersion 12060
ca0ad5bba9e2:167:167 [2] NCCL INFO cudaDriverVersion 12060
ca0ad5bba9e2:168:168 [3] NCCL INFO Bootstrap : Using eth0:172.19.2.2<0>
ca0ad5bba9e2:166:166 [1] NCCL INFO NET/Plugin: No plugin found (libnccl-net.so)
ca0ad5bba9e2:166:166 [1] NCCL INFO NET/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-net.so
ca0ad5bba9e2:166:166 [1] NCCL INFO NET/Plugin: Using internal network plugin.
ca0ad5bba9e2:167:167 [2] NCCL INFO Bootstrap : Using eth0:172.19.2.2<0>
ca0ad5bba9e2:168:168 [3] NCCL INFO NET/Plugin: No plugin found (libnccl-net.so)
ca0ad5bba9e2:168:168 [3] NCCL INFO NET/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-net.so
ca0ad5bba9e2:168:168 [3] NCCL INFO NET/Plugin: Using internal network plugin.
ca0ad5bba9e2:167:167 [2] NCCL INFO NET/Plugin: No plugin found (libnccl-net.so)
ca0ad5bba9e2:167:167 [2] NCCL INFO NET/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-net.so
ca0ad5bba9e2:167:167 [2] NCCL INFO NET/Plugin: Using internal network plugin.
ca0ad5bba9e2:166:166 [1] NCCL INFO Comm config Blocking set to 1
ca0ad5bba9e2:168:168 [3] NCCL INFO Comm config Blocking set to 1
ca0ad5bba9e2:167:167 [2] NCCL INFO Comm config Blocking set to 1
ca0ad5bba9e2:168:408 [3] NCCL INFO NET/IB : No device found.
ca0ad5bba9e2:165:406 [0] NCCL INFO NET/IB : No device found.
ca0ad5bba9e2:167:409 [2] NCCL INFO NET/IB : No device found.
ca0ad5bba9e2:165:406 [0] NCCL INFO NET/Socket : Using [0]eth0:172.19.2.2<0>
ca0ad5bba9e2:168:408 [3] NCCL INFO NET/Socket : Using [0]eth0:172.19.2.2<0>
ca0ad5bba9e2:167:409 [2] NCCL INFO NET/Socket : Using [0]eth0:172.19.2.2<0>
ca0ad5bba9e2:167:409 [2] NCCL INFO Using non-device net plugin version 0
ca0ad5bba9e2:165:406 [0] NCCL INFO Using non-device net plugin version 0
ca0ad5bba9e2:167:409 [2] NCCL INFO Using network Socket
ca0ad5bba9e2:165:406 [0] NCCL INFO Using network Socket
ca0ad5bba9e2:168:408 [3] NCCL INFO Using non-device net plugin version 0
ca0ad5bba9e2:168:408 [3] NCCL INFO Using network Socket
ca0ad5bba9e2:166:407 [1] NCCL INFO NET/IB : No device found.
ca0ad5bba9e2:166:407 [1] NCCL INFO NET/Socket : Using [0]eth0:172.19.2.2<0>
ca0ad5bba9e2:166:407 [1] NCCL INFO Using non-device net plugin version 0
ca0ad5bba9e2:166:407 [1] NCCL INFO Using network Socket
ca0ad5bba9e2:165:406 [0] NCCL INFO ncclCommInitRank comm 0x6fc95230 rank 0 nranks 4 cudaDev 0 nvmlDev 0 busId 30 commId 0xeb7f02e57c610b61 - Init START
ca0ad5bba9e2:167:409 [2] NCCL INFO ncclCommInitRank comm 0x821f2450 rank 2 nranks 4 cudaDev 2 nvmlDev 2 busId 50 commId 0xeb7f02e57c610b61 - Init START
ca0ad5bba9e2:168:408 [3] NCCL INFO ncclCommInitRank comm 0x1c60e350 rank 3 nranks 4 cudaDev 3 nvmlDev 3 busId 60 commId 0xeb7f02e57c610b61 - Init START
ca0ad5bba9e2:166:407 [1] NCCL INFO ncclCommInitRank comm 0x6ce446e0 rank 1 nranks 4 cudaDev 1 nvmlDev 1 busId 40 commId 0xeb7f02e57c610b61 - Init START
ca0ad5bba9e2:167:409 [2] NCCL INFO Setting affinity for GPU 2 to 3fff,ffffffff
ca0ad5bba9e2:167:409 [2] NCCL INFO NVLS multicast support is not available on dev 2
ca0ad5bba9e2:168:408 [3] NCCL INFO Setting affinity for GPU 3 to 3fff,ffffffff
ca0ad5bba9e2:168:408 [3] NCCL INFO NVLS multicast support is not available on dev 3
ca0ad5bba9e2:166:407 [1] NCCL INFO Setting affinity for GPU 1 to 3fff,ffffffff
ca0ad5bba9e2:165:406 [0] NCCL INFO Setting affinity for GPU 0 to 3fff,ffffffff
ca0ad5bba9e2:166:407 [1] NCCL INFO NVLS multicast support is not available on dev 1
ca0ad5bba9e2:165:406 [0] NCCL INFO NVLS multicast support is not available on dev 0
ca0ad5bba9e2:168:408 [3] NCCL INFO comm 0x1c60e350 rank 3 nRanks 4 nNodes 1 localRanks 4 localRank 3 MNNVL 0
ca0ad5bba9e2:166:407 [1] NCCL INFO comm 0x6ce446e0 rank 1 nRanks 4 nNodes 1 localRanks 4 localRank 1 MNNVL 0
ca0ad5bba9e2:165:406 [0] NCCL INFO comm 0x6fc95230 rank 0 nRanks 4 nNodes 1 localRanks 4 localRank 0 MNNVL 0
ca0ad5bba9e2:167:409 [2] NCCL INFO comm 0x821f2450 rank 2 nRanks 4 nNodes 1 localRanks 4 localRank 2 MNNVL 0
ca0ad5bba9e2:165:406 [0] NCCL INFO Channel 00/02 :    0   1   2   3
ca0ad5bba9e2:167:409 [2] NCCL INFO Trees [0] 3/-1/-1->2->1 [1] 3/-1/-1->2->1
ca0ad5bba9e2:166:407 [1] NCCL INFO Trees [0] 2/-1/-1->1->0 [1] 2/-1/-1->1->0
ca0ad5bba9e2:168:408 [3] NCCL INFO Trees [0] -1/-1/-1->3->2 [1] -1/-1/-1->3->2
ca0ad5bba9e2:165:406 [0] NCCL INFO Channel 01/02 :    0   1   2   3
ca0ad5bba9e2:167:409 [2] NCCL INFO P2P Chunksize set to 131072
ca0ad5bba9e2:168:408 [3] NCCL INFO P2P Chunksize set to 131072
ca0ad5bba9e2:166:407 [1] NCCL INFO P2P Chunksize set to 131072
ca0ad5bba9e2:165:406 [0] NCCL INFO Trees [0] 1/-1/-1->0->-1 [1] 1/-1/-1->0->-1
ca0ad5bba9e2:165:406 [0] NCCL INFO P2P Chunksize set to 131072
ca0ad5bba9e2:165:406 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct
ca0ad5bba9e2:166:407 [1] NCCL INFO Channel 00 : 1[1] -> 2[2] via SHM/direct/direct
ca0ad5bba9e2:168:408 [3] NCCL INFO Channel 00 : 3[3] -> 0[0] via SHM/direct/direct
ca0ad5bba9e2:165:406 [0] NCCL INFO Channel 01 : 0[0] -> 1[1] via SHM/direct/direct
ca0ad5bba9e2:166:407 [1] NCCL INFO Channel 01 : 1[1] -> 2[2] via SHM/direct/direct
ca0ad5bba9e2:168:408 [3] NCCL INFO Channel 01 : 3[3] -> 0[0] via SHM/direct/direct
ca0ad5bba9e2:167:409 [2] NCCL INFO Channel 00 : 2[2] -> 3[3] via SHM/direct/direct
ca0ad5bba9e2:167:409 [2] NCCL INFO Channel 01 : 2[2] -> 3[3] via SHM/direct/direct
ca0ad5bba9e2:167:409 [2] NCCL INFO Connected all rings
ca0ad5bba9e2:165:406 [0] NCCL INFO Connected all rings
ca0ad5bba9e2:168:408 [3] NCCL INFO Connected all rings
ca0ad5bba9e2:166:407 [1] NCCL INFO Connected all rings
ca0ad5bba9e2:168:408 [3] NCCL INFO Channel 00 : 3[3] -> 2[2] via SHM/direct/direct
ca0ad5bba9e2:168:408 [3] NCCL INFO Channel 01 : 3[3] -> 2[2] via SHM/direct/direct
ca0ad5bba9e2:166:407 [1] NCCL INFO Channel 00 : 1[1] -> 0[0] via SHM/direct/direct
ca0ad5bba9e2:167:409 [2] NCCL INFO Channel 00 : 2[2] -> 1[1] via SHM/direct/direct
ca0ad5bba9e2:166:407 [1] NCCL INFO Channel 01 : 1[1] -> 0[0] via SHM/direct/direct
ca0ad5bba9e2:167:409 [2] NCCL INFO Channel 01 : 2[2] -> 1[1] via SHM/direct/direct
ca0ad5bba9e2:165:406 [0] NCCL INFO Connected all trees
ca0ad5bba9e2:168:408 [3] NCCL INFO Connected all trees
ca0ad5bba9e2:168:408 [3] NCCL INFO threadThresholds 8/8/64 | 32/8/64 | 512 | 512
ca0ad5bba9e2:168:408 [3] NCCL INFO 2 coll channels, 2 collnet channels, 0 nvls channels, 2 p2p channels, 2 p2p channels per peer
ca0ad5bba9e2:165:406 [0] NCCL INFO threadThresholds 8/8/64 | 32/8/64 | 512 | 512
ca0ad5bba9e2:165:406 [0] NCCL INFO 2 coll channels, 2 collnet channels, 0 nvls channels, 2 p2p channels, 2 p2p channels per peer
ca0ad5bba9e2:167:409 [2] NCCL INFO Connected all trees
ca0ad5bba9e2:167:409 [2] NCCL INFO threadThresholds 8/8/64 | 32/8/64 | 512 | 512
ca0ad5bba9e2:167:409 [2] NCCL INFO 2 coll channels, 2 collnet channels, 0 nvls channels, 2 p2p channels, 2 p2p channels per peer
ca0ad5bba9e2:166:407 [1] NCCL INFO Connected all trees
ca0ad5bba9e2:166:407 [1] NCCL INFO threadThresholds 8/8/64 | 32/8/64 | 512 | 512
ca0ad5bba9e2:166:407 [1] NCCL INFO 2 coll channels, 2 collnet channels, 0 nvls channels, 2 p2p channels, 2 p2p channels per peer
ca0ad5bba9e2:167:409 [2] NCCL INFO TUNER/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-tuner.so
ca0ad5bba9e2:167:409 [2] NCCL INFO TUNER/Plugin: Using internal tuner plugin.
ca0ad5bba9e2:167:409 [2] NCCL INFO ncclCommInitRank comm 0x821f2450 rank 2 nranks 4 cudaDev 2 nvmlDev 2 busId 50 commId 0xeb7f02e57c610b61 - Init COMPLETE
ca0ad5bba9e2:166:407 [1] NCCL INFO TUNER/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-tuner.so
ca0ad5bba9e2:168:408 [3] NCCL INFO TUNER/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-tuner.so
ca0ad5bba9e2:166:407 [1] NCCL INFO TUNER/Plugin: Using internal tuner plugin.
ca0ad5bba9e2:168:408 [3] NCCL INFO TUNER/Plugin: Using internal tuner plugin.
ca0ad5bba9e2:165:406 [0] NCCL INFO TUNER/Plugin: Plugin load returned 2 : libnccl-net.so: cannot open shared object file: No such file or directory : when loading libnccl-tuner.so
ca0ad5bba9e2:166:407 [1] NCCL INFO ncclCommInitRank comm 0x6ce446e0 rank 1 nranks 4 cudaDev 1 nvmlDev 1 busId 40 commId 0xeb7f02e57c610b61 - Init COMPLETE
ca0ad5bba9e2:165:406 [0] NCCL INFO TUNER/Plugin: Using internal tuner plugin.
ca0ad5bba9e2:168:408 [3] NCCL INFO ncclCommInitRank comm 0x1c60e350 rank 3 nranks 4 cudaDev 3 nvmlDev 3 busId 60 commId 0xeb7f02e57c610b61 - Init COMPLETE
ca0ad5bba9e2:165:406 [0] NCCL INFO ncclCommInitRank comm 0x6fc95230 rank 0 nranks 4 cudaDev 0 nvmlDev 0 busId 30 commId 0xeb7f02e57c610b61 - Init COMPLETE

  0%|          | 0/15 [00:00<?, ?it/s][rank1]:[W1104 00:25:13.886530274 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank3]:[W1104 00:25:13.586309771 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank0]:[W1104 00:25:13.722113225 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank2]:[W1104 00:25:14.846769943 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())

  7%|▋         | 1/15 [00:09<02:16,  9.72s/it]
 13%|█▎        | 2/15 [00:28<03:15, 15.05s/it]
 20%|██        | 3/15 [00:54<04:01, 20.11s/it]
 27%|██▋       | 4/15 [01:18<03:57, 21.57s/it]
 33%|███▎      | 5/15 [02:00<04:50, 29.08s/it]
 40%|████      | 6/15 [02:22<03:58, 26.53s/it]
 47%|████▋     | 7/15 [02:44<03:20, 25.09s/it]
 53%|█████▎    | 8/15 [03:07<02:49, 24.26s/it]
 60%|██████    | 9/15 [03:46<02:53, 28.97s/it]
 67%|██████▋   | 10/15 [04:08<02:14, 26.83s/it]
                                               
{'loss': 0.0081, 'grad_norm': 0.672950267791748, 'learning_rate': 8e-07, 'refine_loss': 0.0, 'base_loss': 0.12214004430299004, 'refine_frac': 0.0, 'refine_examples': 0, 'base_examples': 150, 'accuracy_pct': 97.86209914358942, 'base_accuracy_pct': 97.86209914358942, 'num_input_tokens_seen': 318708, 'num_target_tokens_seen': 63988, 'train_examples_seen': 600, 'train_tokens_per_second': 1288.524829998523, 'epoch': 10.0}

 67%|██████▋   | 10/15 [04:08<02:14, 26.83s/it]
 73%|███████▎  | 11/15 [04:45<01:59, 29.95s/it]
 80%|████████  | 12/15 [05:08<01:23, 27.81s/it]
 87%|████████▋ | 13/15 [05:46<01:02, 31.01s/it]
 93%|█████████▎| 14/15 [06:08<00:28, 28.07s/it]
100%|██████████| 15/15 [06:47<00:00, 31.57s/it]
                                               
{'train_runtime': 421.4927, 'train_samples_per_second': 2.278, 'train_steps_per_second': 0.036, 'train_loss': 0.0072484869509935376, 'refine_loss': 0.0, 'base_loss': 0.09554537219305834, 'refine_frac': 0.0, 'refine_examples': 0, 'base_examples': 75, 'accuracy_pct': 98.0269556759761, 'base_accuracy_pct': 98.0269556759761, 'num_input_tokens_seen': 468500, 'num_target_tokens_seen': 92776, 'train_examples_seen': 900, 'train_tokens_per_second': 1152.3309313343032, 'epoch': 15.0}



(too many lines)

  0%|          | 0/1 [00:00<?, ?it/s][rank3]:[W1104 01:57:11.797124486 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank0]:[W1104 01:57:11.370625057 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank1]:[W1104 01:57:11.449891756 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank2]:[W1104 01:57:12.944232293 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())

100%|██████████| 1/1 [00:09<00:00,  9.13s/it]
                                             
{'train_runtime': 18.6948, 'train_samples_per_second': 3.209, 'train_steps_per_second': 0.053, 'train_loss': 0.005848773755133152, 'refine_loss': 0.05631496477872133, 'base_loss': 0.10651201812120584, 'refine_frac': 0.13333333333333333, 'refine_examples': 2, 'base_examples': 13, 'accuracy_pct': 97.60147601476015, 'refine_accuracy_pct': 99.23664122137404, 'base_accuracy_pct': 97.08029197080292, 'refine_gain_pp': 2.1563492505711253, 'num_input_tokens_seen': 33832, 'num_target_tokens_seen': 6504, 'train_examples_seen': 60, 'train_tokens_per_second': 4683.943630417689, 'epoch': 1.0}

100%|██████████| 1/1 [00:18<00:00,  9.13s/it]Saving final model to ./model_fine_tuned ...
Saving final model to ./model_fine_tuned ...
Saving final model to ./model_fine_tuned ...
Cleanup warn ./model_fine_tuned/checkpoint-1: [Errno 2] No such file or directory: 'rng_state_1.pth'
Training completed successfully!

100%|██████████| 1/1 [00:18<00:00, 18.33s/it]
Saving final model to ./model_fine_tuned ...
Cleaned ./model_fine_tuned/checkpoint-1
Training completed successfully!
Cleanup warn ./model_fine_tuned/checkpoint-1: [Errno 2] No such file or directory: 'tokenizer_config.json'
Training completed successfully!
ca0ad5bba9e2:3692:3845 [1] NCCL INFO [Service thread] Connection closed by localRank 1
ca0ad5bba9e2:3693:3846 [2] NCCL INFO [Service thread] Connection closed by localRank 2
ca0ad5bba9e2:3692:3873 [1] NCCL INFO comm 0x35e43840 rank 1 nranks 4 cudaDev 1 busId 40 - Abort COMPLETE
ca0ad5bba9e2:3693:3874 [2] NCCL INFO comm 0x1c2f5a00 rank 2 nranks 4 cudaDev 2 busId 50 - Abort COMPLETE
ca0ad5bba9e2:3694:3847 [3] NCCL INFO [Service thread] Connection closed by localRank 3
ca0ad5bba9e2:3694:3875 [3] NCCL INFO comm 0x2920b9b0 rank 3 nranks 4 cudaDev 3 busId 60 - Abort COMPLETE
Tokenizer saved.
Training completed successfully!
[rank0]:[W1104 01:57:26.590675841 ProcessGroupNCCL.cpp:1496] Warning: WARNING: destroy_process_group() was not called before program exit, which can leak resources. For more info, please see https://pytorch.org/docs/stable/distributed.html#shutdown (function operator())
ca0ad5bba9e2:3691:3844 [0] NCCL INFO [Service thread] Connection closed by localRank 0
ca0ad5bba9e2:3691:3876 [0] NCCL INFO comm 0x47630cc0 rank 0 nranks 4 cudaDev 0 busId 30 - Abort COMPLETE
Training completed.
TTT (final) successful. Using: ./model_fine_tuned
Cleaned up directory: model_fine_tuned__mini_lr_interp
TTT successful. Using: ./model_fine_tuned
Running inference on 21 active tasks…
Detected seq2seq for inference: ./model_fine_tuned
Detected up to 4 GPU worker(s) for model_fine_tuned. Total keys: 21
Inference runtime configuration:
  • Per-device batch size: 5
  • Gradient accumulation: 1
  • Global batch size: 20 (workers=4)
  • Precision: autocast bfloat16
  • Dynamic batching: off
  • Generation: beams=4; returns=4; temperature=0.0; top_p=0.95
Launching 4 worker(s) after load balancing (assigned: 4, standby: 0)
Rank 0: 15 tasks (est load 15)
Rank 1: 15 tasks (est load 15)
Rank 2: 15 tasks (est load 15)
Rank 3: 15 tasks (est load 15)

2025-11-04 01:57:36.444820: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:477] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762221456.465928    3882 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762221456.472781    3882 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
Rank 0 Collect: 100%|██████████| 15/15 [00:00<00:00, 1753.18task/s]
Global batches:   0%|          | 0/3 [00:00<?, ?batch/s]2025-11-04 01:57:41.865580: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:477] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762221461.886347    3928 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762221461.893063    3928 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
Global batches:  33%|███▎      | 1/3 [00:06<00:12,  6.18s/batch]2025-11-04 01:57:47.216837: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:477] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762221467.237695    4042 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762221467.244382    4042 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
2025-11-04 01:57:52.534956: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:477] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1762221472.556055    4109 cuda_dnn.cc:8310] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1762221472.562799    4109 cuda_blas.cc:1418] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
Global batches: 100%|██████████| 3/3 [00:37<00:00, 12.43s/batch]

📊 SUMMARY:
Workers: 4, Successful: 4, Failed: 0, Empty: 0
GPU inference complete. Total results: 60 across 21 tasks
Cleaning fine-tuned model directory: ./model_fine_tuned
Cleaned up directory: ./model_fine_tuned
Updating submission…
Saving submission with 240 challenge IDs to submission.json...
Submission saved successfully.

📊 Scoring progress after Run 1 …

📝 No solutions file found for scoring (based on /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json)
📝 No scoring available
🔍 Applying confidence-based filtering…

--- Applying Confidence-Based Task Filtering ---
Cross-task vote statistics: mean=3.71, std=2.12
Top vote counts: [10, 8, 6, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1]
Confidence filtering: 0 tasks met criteria and were filtered.
21 tasks remain active for further processing.
Active tasks remaining: 21
Run 1 complete in 3064.6s | elapsed 5718.6s | active remaining 21

🎯 SCORING SUMMARY AFTER MODEL 2/2: codet5-large-v3
============================================================

📝 No solutions file found for scoring (based on /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json)
📝 No scoring available for this model
{'=' * 60}

======================================================================
ALL MODEL PROCESSING COMPLETE
======================================================================
Total execution time: 5718.6s
Active tasks remaining: 21
Final submission: submission.json
Saving submission with 240 challenge IDs to submission.json...
Submission saved successfully.
Submission generation finished.
--- Final Post-processing Stats (All Runs) ---
Total raw model outputs: 480
Parsed by output_to_grid: 457 (95.21%)
Decoded & validated (of total raw): 449 (93.54%)

📝 No solutions file found for scoring (based on /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json)

======================================================================
✅ COMPLETED: ARC_1104_0022_PROD_Mixed_challenges_TTT
🆔 Run ID: run_20251104_002312_e3b02fed
📁 Run logs: run_logs/run_20251104_002312_e3b02fed.json

📦 Session archive created: session_logs/arc_session_1762215792_score0.000_runs2_unknown_codet5-large_codet5-large-v3.zip
======================================================================


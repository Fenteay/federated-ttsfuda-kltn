# 🎓 Federated Learning + TT-SFUDA: Complete Learning Guide for Lung Datasets

This guide explains **how the federated demo works** and **how to adapt it for lung datasets (Shenzhen, JSRT, Montgomery)**.

---

## 📚 Table of Contents
1. [Core Concepts](#core-concepts)
2. [Architecture Comparison](#architecture-comparison)
3. [The 3 Critical Files](#the-3-critical-files)
4. [Data Flow Deep Dive](#data-flow-deep-dive)
5. [Checkpoint Handling](#checkpoint-handling)
6. [Lung-Specific Adaptations](#lung-specific-adaptations)
7. [Implementation Checklist](#implementation-checklist)

---

## Core Concepts

### What is Federated Learning?
```
Sequential TT-SFUDA (Current):
┌─────────────────────────────────┐
│ Shenzhen (train source model)   │
├─────────────────────────────────┤
│ JSRT (adapt model sequentially) │ → dice_jsrt
├─────────────────────────────────┤
│ Montgomery (adapt model)         │ → dice_montgomery
└─────────────────────────────────┘
Time: sequential (hours)

Federated TT-SFUDA (New):
        Shenzhen → Trained Source Model
             │
             ▼
      Global Model (Round 1)
             │
    ┌────────┼────────┐
    ▼        ▼        ▼
  JSRT   Montgomery  (+ Shenzhen as eval-only)
    │        │        │
    └────────┼────────┘
             ▼
    FedAvg Aggregation
             │
    Global Model (Round 2)
             │
    (Repeat for N rounds)
             
Time: parallel-per-client (faster if multiple GPUs, or serialized if shared GPU)
Benefit: Each client learns independently, then models are aggregated → better global model
```

### Why Federated for Medical Imaging?
1. **Privacy**: Each institution keeps their data locally
2. **Collaboration**: Models improve via aggregation
3. **Efficiency**: Parallel training if multiple GPUs available
4. **Robustness**: One dataset down ≠ pipeline fails

---

## Architecture Comparison

### Sequential (Current)
```
run_lung_ttsfuda.ps1
├─ Prepare data
├─ Train source on Shenzhen
│  Output: models/shenzhen_unet/model.pth
├─ Adapt to JSRT (reads source model)
│  Output: adapted_target_model_jsrt.pth
└─ Adapt to Montgomery (reads source model)
   Output: adapted_target_model_montgomery.pth

Timing: 1-2 hours per adaptation (sequential)
GPU: Single GPU, fully utilized per step
```

### Federated (New)
```
Windows Host (Server)
│
├─ SuperLink (port 9091/9092/9093) ← Flower coordination
│
├─ ServerApp ← Aggregates models
│  • Loads source model from checkpoint
│  • Initializes FedAvg strategy
│  • For each round:
│    - Sends global_model to clients
│    - Receives adapted_models
│    - Aggregates via FedAvg
│    - Saves global_model
│
└─ Clients (3x):
   ├─ Shenzhen Client (Docker/Local)
   │  └─ TT-SFUDA adaptation (eval-only in some setups)
   ├─ JSRT Client (Docker/Local)
   │  └─ TT-SFUDA adaptation (full training)
   └─ Montgomery Client (Docker/Local)
      └─ TT-SFUDA adaptation (full training)

Timing: 1-2 hours per round (parallel or serialized by GPU lock)
GPU: Serialized via FileLock (ttsfuda.lock)
Rounds: N rounds of federation (typically 3-5)
```

---

## The 3 Critical Files

### **File 1: `server_app.py`** - Flower Server

**Purpose:** Coordinate federation, aggregate models

**Key Logic:**
```python
# 1. Initialize global model from checkpoint
source_checkpoint = 'checkpoints/shenzhen_unet_model.pth'
global_model = load_model(source_checkpoint)

# 2. Define aggregation strategy
strategy = FedAvg(
    fraction_fit=1.0,           # Use ALL clients (100%)
    min_fit_clients=3,          # Need 3 clients minimum
    min_available_clients=3,    # Must have 3 available
)

# 3. Server runs for N rounds
# Each round:
#   - Send global_model to all clients
#   - Clients run TT-SFUDA locally
#   - Clients return adapted_model
#   - Server aggregates: new_global = (model_1 + model_2 + model_3) / 3
#   - Save new_global
#   - Repeat

return ServerAppCallable(
    config=ServerConfig(num_rounds=5),  # Run 5 rounds
    strategy=strategy,
)
```

**What's Different from Demo?**
- Demo uses CHASE/RITE/HRF (medical image segmentation)
- Lung version uses Shenzhen/JSRT/Montgomery (also medical image segmentation)
- Same pattern, different dataset names + configs

---

### **File 2: `client_app.py`** - Flower Client

**Purpose:** Receive global model, run TT-SFUDA, return adapted model

**Key Logic:**
```python
@app.train()
def train(context: Context) -> TrainResultsAndStatus:
    """
    Called once per round by Flower.
    
    Input: global_model (from server via context)
    Output: adapted_model (trained via TT-SFUDA)
    """
    
    # 1. Extract global model from Flower context
    global_model = context.state.parameters_to_ndarrays(...)
    
    # 2. Load client config (which target? which data?)
    config = load_config(context.node.config_path)
    # config.target = 'jsrt'
    # config.train_images = 'data/jsrt/train/images'
    # config.train_masks = 'data/jsrt/train/masks'  (zeros)
    # config.test_images = 'data/jsrt/test/images'
    # config.test_masks = 'data/jsrt/test/masks'    (ground truth)
    
    # 3. Run TT-SFUDA locally (Stage 1 + Stage 2)
    adapted_model, metrics = run_tt_sfuda_federated(
        global_model=global_model,
        target_data_dir=config.train_images,
        output_checkpoint=f'runtime/jsrt/round_{round_num}/adapted_student.pth'
    )
    # Returns:
    #   adapted_model: UNet with updated weights (from pseudo-label + teacher-student)
    #   metrics: {'dice': 0.904, 'delta': 0.005, 'loss': 0.123}
    
    # 4. Convert model back to Flower format + return
    weights = ndarrays_to_parameters(...)
    return TrainResultsAndStatus(
        status=Status(...),
        weights=weights,
        metrics=metrics
    )
```

**What Happens Inside TT-SFUDA?**
```
Input: global_model (from server)
  ↓
Stage 1: Pseudo-Label Generation
  - Use global_model in eval mode to create pseudo-labels
  - Apply uncertainty voting (entropy-based selection)
  - Filter low-confidence predictions
  - Result: pseudo_labels for unlabeled target data
  ↓
Stage 2: Teacher-Student Consistency
  - Teacher: global_model (fixed)
  - Student: new model (trained)
  - Loss: consistency between teacher (strong aug) and student (weak aug)
  - Upsampling loss for boundary refinement
  ↓
Output: adapted_model (updated student)
```

---

### **File 3: `runner.py`** - Orchestrates TT-SFUDA

**Purpose:** Run TT-SFUDA as a subprocess and collect results

**Key Logic:**
```python
def run_tt_sfuda_federated(
    global_model: nn.Module,
    target_data_dir: str,
    config: dict,
    round_num: int,
    output_checkpoint: str
) -> Tuple[nn.Module, dict]:
    """
    Orchestrate TT-SFUDA subprocess.
    
    Steps:
    1. Copy vendor/TT_SFUDA_2D → runtime/jsrt/round_001/TT_SFUDA_2D/
    2. Save input model: runtime/jsrt/round_001/incoming_global_full.pth
    3. Materialize config with checkpoint paths
    4. Acquire GPU lock (wait until free)
    5. Run: subprocess.run(['python', 'TT_SFUDA_2D/tt_sfuda_2d.py', ...])
    6. Parse Dice from stdout (via regex)
    7. Load output model: runtime/jsrt/round_001/adapted_student.pth
    8. Release GPU lock
    9. Return (adapted_model, metrics)
    """
```

**Why Subprocess + GPU Lock?**
- Subprocess: Isolates GPU memory, easy cleanup
- GPU Lock: Serializes access (only 1 TT-SFUDA at a time on RTX 3050)

```
Client 1: Acquire lock → Run TT-SFUDA → Release lock
Client 2: Wait for lock → Acquire lock → Run TT-SFUDA → Release lock
Client 3: Wait for lock → Acquire lock → Run TT-SFUDA → Release lock
```

---

## Data Flow Deep Dive

### **Example: Round 2 of 5**

```
┌─────────────────────────────────────────────────────────┐
│ SERVER (Windows Host)                                  │
│                                                         │
│  global_model_round_1.pth (result of round 1)         │
│  ↓                                                      │
│  broadcast to all 3 clients                            │
└─────────────────────────────────────────────────────────┘
         │                  │                  │
    ┌────▼──────┐      ┌────▼──────┐      ┌────▼──────┐
    │ JSRT      │      │ Montgomery │      │ Shenzhen  │
    │ Client    │      │ Client     │      │ Client    │
    │ (Docker)  │      │ (Docker)   │      │ (Docker)  │
    └────┬──────┘      └────┬───────┘      └────┬──────┘
         │                  │                    │
         │ receive          │ receive            │ receive
         │ global_model     │ global_model       │ global_model
         ↓                  ↓                    ↓

    1. Save to: runtime/jsrt/round_002/incoming_global_full.pth
    
    2. Create subprocess + acquire GPU lock
    
    3. Run:
       python vendor/TT_SFUDA_2D/tt_sfuda_2d.py \
         --source shenzhen_unet \
         --target jsrt \
         --input-checkpoint incoming_global_full.pth \
         --output-checkpoint adapted_student.pth
    
    4. Inside TT-SFUDA:
       a) Load global_model from incoming_global_full.pth
       b) Load target data from data/jsrt/train/images
       c) Stage 1: Pseudo-label generation
       d) Stage 2: Teacher-student training
       e) Save adapted_student to: adapted_student.pth
       f) Print metrics: "Adapted target model dice: 0.906"
    
    5. Parse stdout:
       dice = 0.906
    
    6. Load adapted_student.pth into memory
    
    7. Release GPU lock

    Return to Flower:
    └─→ adapted_model, {"dice": 0.906, "delta": 0.005}
         │                  │                  │
         └────────────┬──────┘                  │
                      ↓                         ↓
                   Wait for all 3 clients to finish
                      │
         ┌────────────┴────────────┐
         ↓                         ↓
    Aggregation (FedAvg)
    new_global = (model_jsrt + model_montgomery + model_shenzhen) / 3
         ↓
    Save: runtime/server/global_model_round_002.pth
         ↓
    Round 3...
```

---

## Checkpoint Handling

### **The Problem**
```
Flower framework expects:
- Model parameters: list of numpy arrays (floats)

TT-SFUDA model contains:
- Conv weights (float32) ✓
- Batch norm weights (float32) ✓
- Batch norm buffers (running_mean, running_var) ← NOT float!
- Num_batches_tracked ← int64!

If we send ALL parameters to server:
- Aggregation breaks on non-float types
- Server tries to sum integers → wrong semantics
```

### **The Solution: Checkpoint Splitting**

```python
# Full state (all parameters + buffers)
full_state = model.state_dict()
# {
#   'conv1.weight': tensor (float32),
#   'conv1.bias': tensor (float32),
#   'bn1.weight': tensor (float32),
#   'bn1.running_mean': tensor (float32),  ← Buffer!
#   'bn1.running_var': tensor (float32),   ← Buffer!
#   'bn1.num_batches_tracked': tensor(int64)  ← NOT FLOAT!
# }

# Extract only floating-point parameters
floating_state = {
    k: v for k, v in full_state.items()
    if v.dtype in [torch.float32, torch.float64]
}
# {
#   'conv1.weight': tensor (float32),
#   'conv1.bias': tensor (float32),
#   'bn1.weight': tensor (float32),
#   'bn1.running_mean': tensor (float32),
#   'bn1.running_var': tensor (float32),
#   # num_batches_tracked is EXCLUDED
# }

# Send to server: only floating_state
# Server aggregates: FedAvg(floating_state_1, floating_state_2, floating_state_3)
# Client receives: aggregated_floating_state

# Merge back:
model.load_state_dict(full_state)  # Restore non-float buffers locally
model.load_state_dict(aggregated_floating_state)  # Override float params from server
# Result: model has aggregated weights + local non-float buffers
```

---

## Lung-Specific Adaptations

### **What Changes from Demo (CHASE/RITE/HRF) → Lung (Shenzhen/JSRT/Montgomery)?**

#### **1. Client Configs** 📝

Demo:
```yaml
# configs/clients/rite.container.yaml
client_id: "rite-001"
target: rite
train_enabled: true
```

Lung (lung equivalent):
```yaml
# configs/clients/jsrt.yaml
client_id: "jsrt-001"
target: jsrt
train_enabled: true
aggregation_weight: 0.33

# Data paths (YOUR paths)
train_images: data/jsrt/train/images
train_masks: data/jsrt/train/masks  # Zeros for unsupervised
test_images: data/jsrt/test/images
test_masks: data/jsrt/test/masks    # Ground truth

# TT-SFUDA params
num_epochs: 20
batch_size: 4
lr: 0.0001
weight_decay: 0.0001
stage1: 15  # Epochs for pseudo-labeling
stage2: 15  # Epochs for teacher-student

# Checkpoints
source_checkpoint: checkpoints/shenzhen_unet_model.pth
```

#### **2. Server Config** 📋

Demo:
```yaml
# configs/server.yaml
num_rounds: 5
num_clients_per_round: 3  # RITE, CHASE, HRF
aggregation_weights:
  - 0.333  # RITE
  - 0.333  # CHASE
  - 0.334  # HRF
```

Lung equivalent:
```yaml
num_rounds: 5
num_clients_per_round: 3  # JSRT, Montgomery, Shenzhen (eval-only)
aggregation_weights:
  - 0.33   # JSRT
  - 0.33   # Montgomery
  - 0.34   # Shenzhen (can be 0 if eval-only)
```

#### **3. Data Structure** 📂

Demo:
```
data/
├─ rite/
│  ├─ train/images/ & masks/0/
│  └─ test/images/ & masks/
├─ chase/
│  ├─ train/images/ & masks/0/
│  └─ test/images/ & masks/
└─ hrf/
   ├─ train/images/ & masks/0/
   └─ test/images/ & masks/
```

Lung:
```
data/
├─ shenzhen/
│  ├─ train/images/ & masks/0/
│  └─ test/images/ & masks/
├─ jsrt/
│  ├─ train/images/ & masks/0/
│  └─ test/images/ & masks/
└─ montgomery/
   ├─ train/images/ & masks/0/
   └─ test/images/ & masks/
```

**Already have this from `prepare_lung_data.py`!** ✅

#### **4. Checkpoints** 🏷️

Demo:
```
checkpoints/
└─ chase_unet_model.pth  ← Source model
```

Lung:
```
checkpoints/
└─ shenzhen_unet_model.pth  ← Source model (from train_source.py)
```

**You already have this at:** `models/shenzhen_unet/model.pth` ✅

---

## Implementation Checklist

### **Phase 1: Setup (2-3 hours)**
- [ ] Create federated folder structure
- [ ] Copy config files
- [ ] Create runner.py (orchestrate TT-SFUDA subprocess)
- [ ] Create server_app.py (Flower server)
- [ ] Create client_app.py (Flower client)
- [ ] Create config loader (config.py)
- [ ] Test local_run.py (single client without federation)

### **Phase 2: Integration (2-3 hours)**
- [ ] Copy vendor/TT_SFUDA_2D from E:\Python\.Master\Master\
- [ ] Verify patch_official_ttsfuda.py works
- [ ] Create checkpoint utilities (checkpoints.py)
- [ ] Test server_app.py loads source model
- [ ] Test client_app.py loads and runs TT-SFUDA

### **Phase 3: Federation (2-3 hours)**
- [ ] Start Flower SuperLink
- [ ] Start 3 clients (sequential or Docker)
- [ ] Run 1 round of federation
- [ ] Verify metrics are aggregated
- [ ] Run 3-5 rounds
- [ ] Check global model convergence

### **Phase 4: Evaluation (1-2 hours)**
- [ ] Evaluate global model on test sets
- [ ] Compare dice scores (sequential vs federated)
- [ ] Analyze per-client contributions
- [ ] Create summary dashboard

---

## Key Code Patterns

### **Pattern 1: GPU Lock (Serialization)**
```python
from filelock import FileLock
import time

lock = FileLock('shared/gpu_lock/ttsfuda.lock', timeout=7200)

try:
    with lock:
        # Only one client runs TT-SFUDA here
        print(f"GPU acquired at {time.time()}")
        subprocess.run(['python', 'TT_SFUDA_2D/tt_sfuda_2d.py', ...])
        print(f"GPU released at {time.time()}")
except Timeout:
    logger.error("Could not acquire GPU lock after 2 hours!")
```

### **Pattern 2: Checkpoint I/O via Subprocess**
```bash
# Pseudo-code for TT-SFUDA wrapper
python tt_sfuda_2d.py \
  --source shenzhen_unet \
  --target jsrt \
  --input-checkpoint /path/incoming_global_full.pth \  # ← From server
  --output-checkpoint /path/adapted_student.pth        # ← Return to server
  --max-train-steps 0
```

### **Pattern 3: Metric Parsing from Stdout**
```python
import re

# TT-SFUDA prints:
# "Adapted target model dice: 0.906"

output = subprocess.run(
    ['python', 'tt_sfuda_2d.py', ...],
    capture_output=True,
    text=True
)

match = re.search(r'Adapted target model dice: ([\d.]+)', output.stdout)
if match:
    dice = float(match.group(1))
else:
    logger.warning("Could not parse dice score from TT-SFUDA output")
```

---

## Summary

| Aspect | Demo (CHASE/RITE) | Lung (Shenzhen/JSRT/Montgomery) |
|--------|-------------------|--------------------------------|
| Source Dataset | CHASE or HRF | Shenzhen |
| Target Datasets | RITE, HRF (or CHASE) | JSRT, Montgomery |
| Source Model | `checkpoints/chase_unet_model.pth` | `checkpoints/shenzhen_unet_model.pth` |
| Client Config Template | `configs/clients/rite.container.yaml` | `configs/clients/jsrt.yaml` |
| Data Structure | `data/rite/train/images/`, etc. | `data/jsrt/train/images/`, etc. |
| Federation Strategy | FedAvg | FedAvg |
| Rounds | 5 | 3-5 |
| GPU Serialization | FileLock (shared RTX 3050) | FileLock (shared GPU) |
| Checkpoint Splitting | floating_state_dict | floating_state_dict |

**The core algorithm is IDENTICAL. Only dataset names and paths change.**

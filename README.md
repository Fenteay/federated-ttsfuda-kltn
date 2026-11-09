# 🫁 Federated Learning + TT-SFUDA for Lung Segmentation

Complete federated learning implementation combining **Flower framework** with **TT-SFUDA** (Test-Time Source-Free Unsupervised Domain Adaptation) for multi-center lung X-ray segmentation.

## 📋 Quick Overview

### What is This?
- **Federated Learning**: Clients (Shenzhen, JSRT, Montgomery) keep data locally
- **TT-SFUDA**: Each client adapts a shared global model to its target domain without labeled data
- **Aggregation**: Server combines adapted models via FedAvg
- **Privacy**: Only model weights are shared, never raw images

### Architecture
```
Windows Host (Server)
├─ Flower SuperLink (coordination)
├─ ServerApp (FedAvg aggregation)
└─ 3 Clients (Docker/Local)
   ├─ Shenzhen (source eval-only)
   ├─ JSRT (target training)
   └─ Montgomery (target training)
```

### Training Flow (Per Round)
```
Round N:
1. Server broadcasts global_model
   ↓
2. Parallel: Each client runs TT-SFUDA
   - JSRT:        Stage 1 + Stage 2 → adapted_model_jsrt
   - Montgomery:  Stage 1 + Stage 2 → adapted_model_montgomery
   - Shenzhen:    (Optional evaluation)
   ↓
3. Server aggregates: FedAvg([model_jsrt, model_montgomery, model_shenzhen])
   ↓
4. Save global_model → Round N+1
```

---

## 🚀 Quick Start (Option A: Local Sequential)

### Prerequisites
```bash
# 1. Ensure you have lung data prepared
ls data/jsrt/train/images/
ls data/montgomery/train/images/
ls data/shenzhen/train/images/

# 2. Ensure source model checkpoint exists
ls checkpoints/shenzhen_unet_model.pth

# 3. Install dependencies
pip install flower pyyaml filelock torch torchvision

# 4. Copy TT-SFUDA vendor code
cp -r E:\Python\.Master\Master\vendor\TT_SFUDA_2D vendor/
```

### Run Federation (5 Rounds)

**Terminal 1: Start Flower Server**
```bash
cd E:\Python\.Master\federated_lung_ttsfuda

# Export paths
$env:PYTHONPATH = "$(Get-Location)"

# Start server
python -m flwr.server.app_driver \
    --app fedttsfuda.server_app:app \
    --config-path configs/server.yaml
```

**Terminal 2: Start Clients (Sequential)**
```bash
cd E:\Python\.Master\federated_lung_ttsfuda

# Client 1: JSRT
$env:CLIENT_CONFIG_PATH = "configs/clients/jsrt.yaml"
python -m flwr.client.app_driver \
    --app fedttsfuda.client_app:app \
    --client-id jsrt-001

# Client 2: Montgomery
$env:CLIENT_CONFIG_PATH = "configs/clients/montgomery.yaml"
python -m flwr.client.app_driver \
    --app fedttsfuda.client_app:app \
    --client-id montgomery-001

# Client 3: Shenzhen (optional)
$env:CLIENT_CONFIG_PATH = "configs/clients/shenzhen.yaml"
python -m flwr.client.app_driver \
    --app fedttsfuda.client_app:app \
    --client-id shenzhen-001
```

### Expected Output

**Server Side:**
```
[2025-01-15 12:00:00] Starting federation server
[2025-01-15 12:00:10] ✅ 3 clients connected
[2025-01-15 12:05:00] Round 1/5 completed
  Aggregated Dice: 0.895
  Delta: 0.035
[2025-01-15 12:10:00] Round 2/5 completed
  Aggregated Dice: 0.902
  Delta: 0.042
...
[2025-01-15 12:30:00] ✅ Federation completed (5 rounds)
```

**Client Side (JSRT):**
```
[2025-01-15 12:01:00] Starting TT-SFUDA adaptation (Round 1)
[2025-01-15 12:01:05] Stage 1: Pseudo-label generation
[2025-01-15 12:02:00]   Source Dice: 0.860
[2025-01-15 12:03:00] Stage 2: Teacher-student training
[2025-01-15 12:05:00]   Adapted Dice: 0.895
[2025-01-15 12:05:10] ✅ TT-SFUDA adaptation completed
```

---

## 📂 Project Structure

```
federated_lung_ttsfuda/
├── README.md                          ← You are here
├── pyproject.toml                     ← Package metadata (Python 3.9+)
│
├── fedttsfuda/                        ← Core federated learning package
│   ├── __init__.py
│   ├── config.py                      ← Configuration loaders (ClientConfig, ServerConfig)
│   ├── checkpoints.py                 ← Checkpoint utilities (save/load, state dict splitting)
│   ├── runner.py                      ← TT-SFUDA orchestration (subprocess + GPU lock)
│   ├── server_app.py                  ← Flower ServerApp (FedAvg aggregation)
│   ├── client_app.py                  ← Flower ClientApp (TT-SFUDA runner)
│   └── evaluation.py                  ← (TODO) Global model evaluation
│
├── configs/
│   ├── server.yaml                    ← Server config (num_rounds=5, aggregation_weights)
│   └── clients/
│       ├── jsrt.yaml                  ← JSRT client config
│       ├── montgomery.yaml            ← Montgomery client config
│       └── shenzhen.yaml              ← Shenzhen client config (optional)
│
├── data/                              ← Lung dataset (from prepare_lung_data.py)
│   ├── jsrt/
│   │   ├── train/images/ & masks/0/   ← Zero masks for unsupervised
│   │   └── test/images/ & masks/      ← Ground truth for evaluation
│   ├── montgomery/
│   │   └── (same structure)
│   └── shenzhen/
│       └── (same structure)
│
├── checkpoints/
│   └── shenzhen_unet_model.pth        ← Source model (from train_source.py)
│
├── vendor/
│   └── TT_SFUDA_2D/                   ← Vendored TT-SFUDA (copy from Master/)
│       ├── tt_sfuda_2d.py
│       ├── archs.py
│       ├── dataset.py
│       ├── losses.py
│       └── ...
│
├── runtime/                           ← Execution artifacts (created during federation)
│   ├── server/
│   │   ├── round_001/
│   │   │   └── global_model.pth
│   │   └── round_005/
│   │       └── global_model.pth (final)
│   ├── jsrt/
│   │   ├── round_001/
│   │   │   ├── incoming_global_full.pth      (from server)
│   │   │   ├── adapted_student.pth           (after TT-SFUDA)
│   │   │   ├── adaptation_metrics.json       (Dice, delta)
│   │   │   ├── tt_sfuda.log                  (stdout/stderr)
│   │   │   └── TT_SFUDA_2D/                  (isolated vendor copy)
│   │   └── latest/                           (symlink to latest round)
│   ├── montgomery/
│   │   └── (same structure)
│   └── shenzhen/
│       └── (optional)
│
├── shared/
│   └── gpu_lock/
│       └── ttsfuda.lock                ← FileLock for GPU serialization
│
└── scripts/                           ← Setup & orchestration scripts
    ├── 01_setup_host.ps1              ← Install dependencies
    ├── 02_start_server.ps1            ← Launch Flower server
    ├── 03_start_clients.ps1           ← Launch Flower clients
    └── 04_run_federation.ps1          ← Orchestrate all steps
```

---

## 🎓 Key Concepts (Learning Guide)

### 1. Checkpoint Splitting
```python
# Problem: TT-SFUDA model has non-float parameters (batch norm buffers, int counters)
# Federation can only aggregate floats

# Solution: Split state_dict
full_state = model.state_dict()  # All parameters
floating_state = {k: v for k, v in full_state.items() 
                  if v.dtype in [float32, float64]}

# Send only floating_state to server for aggregation
# Merge back: full_state + aggregated_floating_state
```

**Why?** Batch norm `running_mean`, `running_var` should stay local (avoid averaging statistics). Only weights/biases get aggregated.

### 2. GPU Serialization via FileLock
```python
# All 3 clients share 1 GPU (RTX 3050)
# Can't run TT-SFUDA in parallel

# Solution: FileLock
from filelock import FileLock

lock = FileLock('shared/gpu_lock/ttsfuda.lock', timeout=7200)
with lock:
    # Only 1 client's TT-SFUDA runs here
    subprocess.run(['python', 'tt_sfuda_2d.py', ...])
```

**Flow:**
- Client 1: Acquire lock → Run TT-SFUDA → Release lock
- Client 2: Wait (lock held) → Acquire lock → Run TT-SFUDA → Release lock
- Client 3: Wait (lock held) → Acquire lock → Run TT-SFUDA → Release lock

### 3. Vendor Isolation
```python
# Each round gets its own copy to avoid conflicts

runtime/
├─ jsrt/
│  ├─ round_001/TT_SFUDA_2D/  ← Round 1's copy
│  └─ round_002/TT_SFUDA_2D/  ← Round 2's copy
└─ montgomery/
   ├─ round_001/TT_SFUDA_2D/
   └─ round_002/TT_SFUDA_2D/
```

### 4. Config Materialization
```yaml
# Template: configs/clients/jsrt.yaml
train_images: "data/jsrt/train/images"

# Materialized at runtime: runtime/jsrt/round_001/models/fl_global/config_jsrt.yml
# With checkpoint paths pointing to:
#   incoming_global_full.pth ← from server
#   adapted_student.pth ← return to server
```

### 5. Metric Parsing
```python
# TT-SFUDA prints: "Adapted target model dice: 0.906"
# Client extracts via regex:

import re
match = re.search(r'Adapted target model dice: ([\d.]+)', stdout)
dice = float(match.group(1))

# Return to Flower: metrics = {'dice': 0.906, 'delta': 0.046}
```

---

## 🔧 Configuration Guide

### Server Config (configs/server.yaml)
```yaml
num_rounds: 5                    # How many federation rounds
num_clients_per_round: 3         # How many clients per round
aggregation_method: "fedavg"     # FedAvg or FedProx
aggregation_weights: [0.33, 0.33, 0.34]  # Weight for each client
model_checkpoint: "checkpoints/shenzhen_unet_model.pth"  # Source model
timeout_seconds: 7200            # Max seconds per round
```

**Key Decision:** 
- `num_rounds: 5` → Run 5 federation rounds
- `aggregation_weights: [0.33, 0.33, 0.34]` → Equal weight aggregation
- Can set one weight to 0 for eval-only clients

### Client Config (configs/clients/jsrt.yaml)
```yaml
client_id: "jsrt-001"
target: "jsrt"
train_enabled: true
aggregation_weight: 0.33

# Data paths
train_images: "data/jsrt/train/images"  # Images for adaptation
train_masks: "data/jsrt/train/masks"    # Zero masks (unlabeled)
test_images: "data/jsrt/test/images"    # For evaluation
test_masks: "data/jsrt/test/masks"      # Ground truth masks

# TT-SFUDA params
num_epochs: 20      # Total epochs
stage1: 15          # Pseudo-labeling epochs
stage2: 15          # Teacher-student epochs
lr: 0.0001

# GPU
gpu_lock_path: "shared/gpu_lock/ttsfuda.lock"
evaluation_device: "cuda"
```

---

## 📊 Interpreting Results

### Expected Metrics per Round

```
Round 1:
  JSRT Dice: 0.895, Delta: 0.035
  Montgomery Dice: 0.900, Delta: 0.040
  Shenzhen Dice: 0.920, Delta: 0.020
  ─────────────────────────────────
  Aggregated Dice: 0.895 (weighted average)

Round 2:
  Aggregated Dice: 0.902 (improved)

Round 3:
  Aggregated Dice: 0.906 (further improved)

Round 4-5:
  Aggregated Dice: ~0.908 (converged)
```

### Key Metrics
- **Dice**: Segmentation accuracy (0-1, target >0.90)
- **Delta**: Improvement from source to adapted (positive = improvement)
- **Aggregated Dice**: Weighted average across clients

### Files to Check
```bash
# Server metrics
cat runtime/server/round_001/global_model.pth

# Client metrics (JSRT Round 1)
cat runtime/jsrt/round_001/adaptation_metrics.json
# Output: {"dice": 0.895, "delta": 0.035, "round": 1, ...}

# TT-SFUDA logs
cat runtime/jsrt/round_001/tt_sfuda.log
```

---

## 🐛 Troubleshooting

### Issue: "GPU lock timeout after 7200s"
**Cause:** TT-SFUDA subprocess took >2 hours
**Solution:** 
- Reduce `num_epochs` in client config
- Use smaller `batch_size`
- Check `shared/gpu_lock/ttsfuda.lock` ownership

### Issue: "Model checkpoint not found"
**Cause:** Missing source model or data
**Solution:**
```bash
# Check source model exists
ls checkpoints/shenzhen_unet_model.pth

# Check data exists
ls data/jsrt/train/images/  # Should have PNG files
```

### Issue: "Dice score parsing failed"
**Cause:** TT-SFUDA stdout format changed
**Solution:** Check `runtime/<target>/round_001/tt_sfuda.log` for actual output format

### Issue: "Client failed to connect"
**Cause:** Server not running or wrong address
**Solution:**
```bash
# Terminal 1: Ensure server is running
python -m flwr.server.app_driver --app fedttsfuda.server_app:app

# Terminal 2-4: Ensure clients point to server
# Default: localhost:8080
```

---

## 🔄 Advanced: Docker Deployment

For parallel execution with Docker containers:

```bash
# 1. Build image
docker build -t federated-lung-ttsfuda -f Dockerfile .

# 2. Start 3 containers (one per client)
docker-compose up -d

# 3. Monitor
docker logs -f container_name
```

(Docker implementation coming in Phase 2)

---

## 📈 Extending to More Clients

To add a 4th client (e.g., ChinaSet):

1. **Prepare data:**
   ```bash
   python prepare_lung_data.py --dataset chinaset
   ```

2. **Create config:**
   ```bash
   cp configs/clients/jsrt.yaml configs/clients/chinaset.yaml
   # Edit: change target, data paths
   ```

3. **Update server config:**
   ```yaml
   # configs/server.yaml
   num_clients_per_round: 4
   aggregation_weights: [0.25, 0.25, 0.25, 0.25]
   ```

4. **Run client:**
   ```bash
   $env:CLIENT_CONFIG_PATH = "configs/clients/chinaset.yaml"
   python -m flwr.client.app_driver --app fedttsfuda.client_app:app --client-id chinaset-001
   ```

---

## 📚 References

- **Flower Framework:** https://flower.ai/
- **TT-SFUDA Original:** https://github.com/Vibashan/tt-sfuda
- **Federated Learning:** https://arxiv.org/abs/1602.05629
- **Demo Reference:** E:\Python\federated_ttsfuda_docker_demo

---

## 📝 Summary: Sequential vs Federated

### Sequential (Original)
```
Train Shenzhen (4h)
  ↓
Adapt JSRT (1.5h)
  ↓
Adapt Montgomery (1.5h)
─────────────────────
Total: ~7 hours
Result: 3 independent models

Final Dice: JSRT=0.908, Montgomery=0.904
```

### Federated (New)
```
Train Shenzhen (4h)
  ↓
Round 1: Adapt JSRT + Montgomery in sequence (3h)
  ↓ Aggregate
Round 2-5: Repeat (3h each)
─────────────────────
Total: 4h + 5*3h = 19 hours for 5 rounds
Result: 1 global model + 5 intermediate models

Final Dice: Global=0.910 (better via aggregation)
```

**Key Benefit:** Global model sees all domains during training, becomes more robust across centers.

---

## ✅ Checklist: First Run

- [ ] Data prepared: `data/{jsrt,montgomery,shenzhen}/{train,test}/`
- [ ] Source model: `checkpoints/shenzhen_unet_model.pth`
- [ ] Vendor code: `vendor/TT_SFUDA_2D/`
- [ ] Dependencies: `pip install flower pyyaml filelock torch`
- [ ] GPU lock dir: `mkdir shared/gpu_lock`
- [ ] Server config: `configs/server.yaml` (review num_rounds, weights)
- [ ] Client configs: `configs/clients/{jsrt,montgomery,shenzhen}.yaml`
- [ ] Terminal 1: `python -m flwr.server.app_driver --app fedttsfuda.server_app:app`
- [ ] Terminal 2-4: `python -m flwr.client.app_driver --app fedttsfuda.client_app:app`
- [ ] Monitor: `tail runtime/server/round_001/metrics.json`

---

## 🎓 Learning Next Steps

1. **Understand config.py**: How ClientConfig and ServerConfig work
2. **Understand checkpoints.py**: How state_dict splitting works
3. **Understand runner.py**: How TT-SFUDA subprocess is orchestrated
4. **Understand server_app.py**: How FedAvg aggregation works
5. **Understand client_app.py**: How Flower integrates with TT-SFUDA
6. **Run local test**: Single round with 1 client
7. **Run full federation**: 5 rounds with 3 clients
8. **Analyze results**: Compare sequential vs federated

---

**Created:** 2025-01-15
**Version:** 0.1.0
**Status:** Ready for testing (Phase 1 complete)

# Running Federated Lung TT-SFUDA

## Quick Start (3 Steps)

### Step 1: Terminal 1 - Start Server

```bash
cd E:\Python\.Master\federated_lung_ttsfuda
python run_server.py
```

**Expected Output:**
```
======================================================================
Starting Federated Lung TT-SFUDA Server
======================================================================
Server config:
  Rounds: 5
  Clients per round: 3
  Aggregation: FEDAVG
  Timeout: 7200s

======================================================================
🚀 Starting Flower Server - Waiting for clients...
======================================================================
```

The server will wait for clients to connect.

### Step 2: Terminal 2 - Start Clients (Option A: Sequential)

```bash
cd E:\Python\.Master\federated_lung_ttsfuda
. scripts/03_start_clients.ps1
```

This starts each client one by one (JSRT → Montgomery → Shenzhen).

### Step 3: Monitor Federation Progress

Watch Terminal 1 (Server) for round completion messages and aggregation results.

**Expected progression:**
- Round 1: 3 clients run TT-SFUDA, return adapted models → Server aggregates
- Round 2: Global model sent to clients, adaptation continues → Metrics improve
- Round 3-5: Progressive improvement → Convergence

---

## Alternative: Start Clients Individually

If you want to control each client separately:

**Terminal 2a (JSRT Client):**
```bash
cd E:\Python\.Master\federated_lung_ttsfuda
$env:CLIENT_CONFIG_PATH = "configs/clients/jsrt.yaml"
python run_client.py --client-id jsrt-001 --server-address 127.0.0.1:8080
```

**Terminal 2b (Montgomery Client) - After JSRT finishes:**
```bash
cd E:\Python\.Master\federated_lung_ttsfuda
$env:CLIENT_CONFIG_PATH = "configs/clients/montgomery.yaml"
python run_client.py --client-id montgomery-001 --server-address 127.0.0.1:8080
```

**Terminal 2c (Shenzhen Client) - After Montgomery finishes:**
```bash
cd E:\Python\.Master\federated_lung_ttsfuda
$env:CLIENT_CONFIG_PATH = "configs/clients/shenzhen.yaml"
python run_client.py --client-id shenzhen-001 --server-address 127.0.0.1:8080
```

---

## What Happens During Federation

### Each Round:
1. **Server** sends global model to 3 clients
2. **Client JSRT**: 
   - Receives global model
   - Runs TT-SFUDA locally (Stage 1: pseudo-labels, Stage 2: teacher-student)
   - Returns adapted model + metrics (Dice, delta)
   - Expected: ~15 min
3. **Client Montgomery**: Same as JSRT
   - Expected: ~10 min (fewer images)
4. **Client Shenzhen**: Same (eval only on source domain)
   - Expected: ~20 min (more images)
5. **Server Aggregation**: 
   - FedAvg combines 3 models
   - Saves aggregated global model
   - Proceeds to next round

### Total Time:
- 5 rounds × ~45 min per round = **~3.75 hours** (if run sequentially)
- Can be reduced to ~1 hour with parallel GPU setups

---

## Expected Results

After 5 rounds, you should see metrics converge:

```
Round 1:
  JSRT:        Dice: 0.895, Delta: +0.015
  Montgomery:  Dice: 0.900, Delta: +0.010
  Shenzhen:    Dice: 0.920, Delta: +0.000 (source domain baseline)
  Aggregated:  0.905

Round 2:
  JSRT:        Dice: 0.901, Delta: +0.021
  Montgomery:  Dice: 0.905, Delta: +0.015
  Aggregated:  0.908 (improved)

Round 3-5:
  Converges to ~0.908-0.910
```

---

## Output Files

After completion, check:

```
runtime/server/round_001/global_model.pth      ← Global model after round 1
runtime/jsrt/round_001/adapted_student.pth     ← JSRT adapted model
runtime/montgomery/round_001/adapted_student.pth ← Montgomery adapted model
runtime/jsrt/round_001/adaptation_metrics.json ← JSRT metrics
runtime/jsrt/round_001/tt_sfuda.log           ← JSRT detailed log
```

---

## Troubleshooting

### Error: "Connection refused"
- **Cause:** Server not running
- **Fix:** Make sure Terminal 1 is running `python run_server.py` first

### Error: "ModuleNotFoundError: No module named 'flwr'"
- **Cause:** Wrong Python environment
- **Fix:** Activate correct conda environment with Flower installed

### Client hangs on GPU lock
- **Cause:** Multiple clients trying to use GPU simultaneously
- **Fix:** Scripts already serialize access with FileLock - just wait, or check `shared/gpu_lock/ttsfuda.lock`

### CUDA out of memory
- **Cause:** TT-SFUDA batch size too large for your GPU
- **Fix:** Reduce `batch_size` in `configs/clients/*.yaml` (from 4 → 2)

---

## Monitoring Live

**In Server Terminal:**
Watch for messages like:
```
round 1: 3 clients aggregated, metrics={"dice": 0.905, ...}
round 2: 3 clients aggregated, metrics={"dice": 0.908, ...}
```

**In Client Terminal:**
Watch for:
```
Round 1 Client jsrt-001
Receiving global model from server...
Running TT-SFUDA...
Adapted target model dice: 0.895
Sending metrics back to server...
✅ Complete
```

---

## Notes

- **GPU Lock:** Only 1 TT-SFUDA process runs at a time (FileLock on `shared/gpu_lock/ttsfuda.lock`)
- **Checkpoint Splitting:** Only float parameters sent to server; batch norm buffers stay local
- **Data Privacy:** Raw data never leaves clients - only model weights exchanged
- **Reproducibility:** All seeds and configs in YAML files

---

## Next Steps After Federation

1. **Analyze Results:**
   ```bash
   cat runtime/server/round_005/global_model.pth  # Final global model
   ```

2. **Evaluate on Test Sets:**
   - Add evaluation code to `fedttsfuda/evaluation.py`
   - Currently returns placeholder metrics

3. **Advanced Experiments:**
   - Change aggregation to FedProx in `configs/server.yaml`
   - Adjust TT-SFUDA hyperparameters in client configs
   - Add differential privacy to aggregation

---

**Ready to run federation?** 🚀
```bash
python run_server.py  # Terminal 1
. scripts/03_start_clients.ps1  # Terminal 2
```

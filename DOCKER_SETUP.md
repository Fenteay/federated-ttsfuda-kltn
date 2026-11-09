# Docker Setup for Federated Lung TT-SFUDA

## Kiến Trúc (Architecture)

```
Windows Host
├── Flower SuperLink (port 9091-9093)
├── ServerApp + FedAvg (port 8080)
└── Docker Desktop / WSL2
    ├── JSRT SuperNode + ClientApp
    ├── Montgomery SuperNode + ClientApp
    ├── Shenzhen SuperNode + ClientApp
    └── shared/gpu_lock/ttsfuda.lock
```

**Lợi ích:**
- ✅ 3 clients chạy SONG SONG (không sequential)
- ✅ Mỗi container có 1 GPU, nhưng GPU lock serializes TT-SFUDA
- ✅ Data không bao giờ rời khỏi local containers
- ✅ Chỉ floating model tensors được tổng hợp qua Flower

---

## 1️⃣ Prerequisites

### Windows Side
- Docker Desktop with WSL2 backend
- Python 3.10+ (conda environment)
- NVIDIA GPU with CUDA support
- Flower 1.30.0 installed

### Verification

```powershell
# Check Docker
docker --version

# Check GPU support in Docker
docker run --rm --gpus all nvidia/cuda:11.7.1-runtime nvidia-smi

# Check Python
python --version
pip show flwr
```

---

## 2️⃣ Setup Steps

### Step 1: WSL2 + Docker

```powershell
# Update WSL2
wsl --update

# Enable Docker Desktop WSL2 backend
# (Docker Desktop > Settings > Resources > WSL Integration)
```

### Step 2: Install Flower on Windows Host

```powershell
conda create -n fed_server python=3.10 -y
conda activate fed_server

# Install Flower and server dependencies
pip install flwr==1.30.0 pyyaml torch torchvision numpy scikit-image
```

### Step 3: Prepare Data & Checkpoints

```powershell
cd E:\Python\.Master\federated_lung_ttsfuda

# Verify data exists
Get-ChildItem data\jsrt\train\images | Measure-Object
Get-ChildItem data\montgomery\train\images | Measure-Object
Get-ChildItem data\shenzhen\train\images | Measure-Object

# Verify checkpoint exists
Test-Path checkpoints\shenzhen_unet_model.pth
```

### Step 4: Verify Vendor Code

```powershell
# Check TT-SFUDA files
Get-ChildItem vendor\TT_SFUDA_2D\*.py
```

---

## 3️⃣ Running Federation with Docker

### TERMINAL 1 - Flower SuperLink (Host)

```powershell
# In conda environment
conda activate fed_server

# Start SuperLink
flower-superlink --insecure
```

**Expected output:**
```
Listening on port 9091
Connecting clients on port 9092
Monitoring on port 9093
```

### TERMINAL 2 - ServerApp (Host)

```powershell
cd E:\Python\.Master\federated_lung_ttsfuda
conda activate fed_server

# Start Server
python run_server_simple.py
```

**Expected output:**
```
🚀 Starting Flower Server on 0.0.0.0:8080
Waiting for clients to connect...
[ROUND 1]
```

### TERMINAL 3 - Docker Clients

```powershell
cd E:\Python\.Master\federated_lung_ttsfuda

# Build and start containers
docker compose up -d
```

**Expected output:**
```
Building clientapp-jsrt
Building clientapp-montgomery
Building clientapp-shenzhen
Starting federated-lung-ttsfuda-supernode-jsrt-1
Starting federated-lung-ttsfuda-clientapp-jsrt-1
... (similar for montgomery and shenzhen)
```

---

## 4️⃣ Monitoring

### View Client Logs

```powershell
# JSRT
docker compose logs -f clientapp-jsrt

# Montgomery
docker compose logs -f clientapp-montgomery

# Shenzhen
docker compose logs -f clientapp-shenzhen

# All clients
docker compose logs -f
```

### Check Container Status

```powershell
docker compose ps
```

**Output should show:**
```
NAME                                  STATUS
federated-lung-ttsfuda-supernode-jsrt-1         Up
federated-lung-ttsfuda-clientapp-jsrt-1         Up
federated-lung-ttsfuda-supernode-montgomery-1   Up
federated-lung-ttsfuda-clientapp-montgomery-1   Up
federated-lung-ttsfuda-supernode-shenzhen-1     Up
federated-lung-ttsfuda-clientapp-shenzhen-1     Up
```

### Check GPU Usage

```powershell
# Inside Docker
docker compose exec clientapp-jsrt nvidia-smi

# Or from host
nvidia-smi

# Look for python processes using GPU
```

---

## 5️⃣ Output Files

After each round, check:

```
runtime/jsrt/round_001/
├── adapted_student.pth
├── adaptation_metrics.json
└── tt_sfuda.log

runtime/montgomery/round_001/
├── adapted_student.pth
├── adaptation_metrics.json
└── tt_sfuda.log

runtime/shenzhen/round_001/
├── adapted_student.pth
├── adaptation_metrics.json
└── tt_sfuda.log

runtime/server/round_001/
└── global_model.pth
```

---

## 6️⃣ Timeline

| Phase | Time | What Happens |
|-------|------|--------------|
| Setup | ~10 min | Build Docker images |
| Round 1 | ~45 min | 3 clients run IN PARALLEL |
| Rounds 2-5 | ~45 min each | Progressive improvement |
| **Total** | **~3.75 hours** | Complete federation |

---

## 7️⃣ Troubleshooting

### Docker Build Fails
```powershell
# Clean and rebuild
docker compose down -v
docker system prune -a
docker compose build --no-cache
```

### GPU Not Visible in Container
```powershell
# Check host GPU
nvidia-smi

# Verify Docker GPU support
docker run --rm --gpus all nvidia/cuda:11.7.1-runtime nvidia-smi

# Check compose config
docker compose config | findstr gpu
```

### Port Already in Use
```powershell
# Find process using port
Get-NetTCPConnection -LocalPort 9092 | Select-Object OwningProcess

# Kill it
Stop-Process -Id <PID> -Force

# Or change port in compose file
```

### Containers Exit Immediately
```powershell
# Check logs
docker compose logs

# View full logs with timestamps
docker compose logs --timestamps

# Rebuild with verbose output
docker compose build --verbose
```

### GPU Memory Issues
Edit `docker-compose.yml`:
```yaml
mem_limit: "6g"  # Reduce from 9g
```

And in `configs/clients/*.container.yaml`:
```yaml
batch_size: 2  # Reduce from 4
```

---

## 8️⃣ Useful Commands

```powershell
# Start containers in background
docker compose up -d

# Stop containers
docker compose down

# Remove everything (containers, volumes, networks)
docker compose down -v

# View logs in real-time
docker compose logs -f

# Execute command in running container
docker compose exec clientapp-jsrt ls -la /workspace/runtime

# Build specific image
docker compose build clientapp-jsrt

# Force rebuild (no cache)
docker compose build --no-cache

# View compose configuration
docker compose config
```

---

## 9️⃣ Expected Results

After 5 rounds:

```
Round 1: Global Dice ≈ 0.895-0.900
Round 2: Global Dice ≈ 0.902-0.905
Round 3: Global Dice ≈ 0.905-0.908
Round 4-5: Global Dice ≈ 0.908-0.910 (Converged)
```

Each client's Dice should improve as they receive aggregated models.

---

## 🔟 Important Notes

- **GPU Lock**: Even though 3 clients run in parallel, only 1 TT-SFUDA process uses GPU at a time (FileLock at `/workspace/gpu_lock/ttsfuda.lock`)
- **Data Isolation**: Each container has its own data volume - raw data never goes through Flower
- **Shared Checkpoint**: Source model loaded from `checkpoints/` mounted as read-only
- **Runtime Outputs**: Results written to `runtime/` which is mounted as read-write
- **SuperLink**: Manages client registration and coordination - no human intervention needed
- **Network**: Bridge network `flwr-network` for inter-container communication

---

## 📞 Quick Reference

```powershell
# Terminal 1: SuperLink
flower-superlink --insecure

# Terminal 2: Server  
python run_server_simple.py

# Terminal 3: Docker
docker compose up -d

# Monitor
docker compose logs -f

# Stop
docker compose down
```

That's it! Federation will run across 5 rounds. 🚀

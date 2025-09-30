# London Fire Brigade ML Pipeline - Quick Docker Start

## 🚀 **TL;DR - Start Everything**

```bash
# 1. Start all services
docker-compose up -d

# 2. Verify services are running
docker-compose ps

# 3. Test endpoints
curl http://localhost:5000/     # MLflow (200)
curl http://localhost:8000/health # FastAPI (200)
curl http://localhost:8081/     # Airflow (302)
```

**Access URLs:**
- MLflow: http://localhost:5000
- FastAPI Docs: http://localhost:8000/docs
- Airflow: http://localhost:8081 (admin/admin)

---

## 🐳 **What's Containerized**

| Service | Port | Purpose | Status |
|---------|------|---------|---------|
| **MLflow** | 5000 | Model registry & tracking | ✅ Container |
| **FastAPI** | 8000 | Prediction API | ✅ Container |
| **Airflow** | 8081 | Workflow orchestration | ✅ Container |
| **PostgreSQL** | 5432 | Database backend | ✅ Container |

## 🖥️ **What's NOT Containerized (Native)**

- **Data Processing**: `make_dataset.py`, `prep_data.py` (298K+ records)
- **Model Training**: `run_training.py` (XGBoost  & ensemble)
- **Notebooks**: Development and exploration
- **Virtual Environment**: `venv_fire/`

**Why?** Performance, flexibility, and resource efficiency.

---

## 🔧 **Common Commands**

### Start/Stop
```bash
docker-compose up -d          # Start all
docker-compose down           # Stop all
docker-compose restart fastapi # Restart one service
```

### Logs & Debug
```bash
docker logs lfb_mlflow        # View MLflow logs
docker logs lfb_fastapi       # View API logs
docker logs lfb_airflow_webserver # View Airflow logs
```

### Clean Restart
```bash
docker-compose down
docker-compose up -d --build  # Rebuild and restart
```

---

## 🎯 **Development Workflow**

1. **Data Processing** (Native):
```bash
source venv_fire/bin/activate
python src/data/make_dataset.py
```

2. **Model Training** (Native):
```bash
python src/models/run_training.py
# Models auto-register to containerized MLflow
```

3. **Production API** (Container):
```bash
docker-compose up -d fastapi
# Test: curl http://localhost:8000/docs
```

4. **Workflow Management** (Container):
```bash
# Access Airflow UI: http://localhost:8081
```

---

## 🚨 **Troubleshooting**

**Services won't start?**
```bash
docker-compose logs
```

**Port conflicts?**
```bash
sudo netstat -tulpn | grep :8000
```

**Clean slate?**
```bash
docker-compose down -v  # ⚠️ Deletes data
docker system prune -f
```

---

## ✅ **Verification Checklist**

- [ ] All containers running: `docker-compose ps`
- [ ] MLflow responds: `curl localhost:5000`
- [ ] FastAPI responds: `curl localhost:8000/health`
- [ ] Airflow redirects: `curl localhost:8081`
- [ ] Can access all UIs in browser

**🎉 Ready for production!**

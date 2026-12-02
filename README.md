# AI-Driven Intelligent Health Insurance Premium Optimization and Risk Assessment System

> **Disclaimer:** Predictions are decision-support estimates and not actual insurance underwriting decisions.

## Overview
Health Insurance intelligence platform with premium estimation, risk scoring, claims tracking, and admin review. **Authentication-first flow:** app starts at `/login`, then routes to protected `/dashboard`, `/quotes`, `/claims`, `/admin`.

## Architecture
```
Browser (localhost:3000) → FastAPI (localhost:8000) → Service Layer → ML Layer → MongoDB
          Vite/static             JWT + Hashing          Premium/Risk/Claims
```

## Tech Stack
- Backend: Python 3.11+, FastAPI, Pydantic, scikit-learn, XGBoost, pymongo, python-jose, passlib (pbkdf2_sha256)
- Frontend: Vanilla JS + Vite, HTML5 routing, professional healthcare dashboard styling
- DB: MongoDB (with in-memory fallback if unavailable for demo)
- Tooling: pytest, Docker

## Folder Structure
```
health_insurance_ai/
  backend/app/main.py
  backend/app/api/{auth,users,predictions,claims,admin}.py
  backend/app/services/{auth,premium,risk,quote,claim,user}.py
  backend/app/models/schemas.py
  frontend/{index.html,styles.css,app.js,package.json,vite.config.js}
```

## Environment Variables
Copy `.env.example` → `backend/.env` (and root `.env.example` as reference):
```
MONGODB_URI=mongodb://localhost:27017
DATABASE_NAME=health_insurance_ai
SECRET_KEY=change-this-to-a-strong-random-secret-key-min-32-chars
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60
CORS_ORIGINS=http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000
```

## Quick Start — Windows PowerShell

### 1. Backend (http://localhost:8000)
```powershell
# From project root: CODE\
python -m venv health_insurance_ai\.venv
health_insurance_ai\.venv\Scripts\Activate.ps1
pip install -r health_insurance_ai\backend\requirements.txt
Copy-Item health_insurance_ai\.env.example health_insurance_ai\backend\.env
# Edit health_insurance_ai\backend\.env and set SECRET_KEY

cd health_insurance_ai\backend
uvicorn app.main:app --reload --port 8000
# Docs: http://localhost:8000/docs  Health: http://localhost:8000/health
```

### 2. Frontend (http://localhost:3000)
```powershell
# New terminal, from project root
cd health_insurance_ai\frontend
npm install
npm run dev
# Open http://localhost:3000  -> redirects to /login
```

No Node? Fallback static serve:
```powershell
cd health_insurance_ai\frontend
python -m http.server 3000
# Requires vite.config handling for SPA fallback; prefer npm run dev
```

### 3. MongoDB (optional for demo — app falls back to in-memory if unreachable)
```powershell
# If Docker available
docker-compose up -d mongodb
# Or local MongoDB on 27017
```

Seed admin (optional):
Register via UI with Role=Admin, or POST /api/v1/auth/register with {"name":"Admin","email":"admin@example.com","password":"Admin123!","role":"admin"}

## Routes

### Frontend
| Route | Access | Description |
|-------|--------|-------------|
| `/` | public | Redirects to /login or /dashboard |
| `/login` | public | Full-page login (email, password, Show/Hide, loading, error) |
| `/register` | public | Full name, email, password, confirm, role |
| `/dashboard` | protected | Cards: Latest Premium, Risk Score, Claims, Approval Rate |
| `/quotes` | protected | Age, Children, Sex, Smoker, BMI, Region → Generate Quote |
| `/claims` | protected | Claim Type, Amount, Description → Submit + history |
| `/admin` | admin only | Totals, pending/approved, approval rate, approve/reject |

### Backend API
| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /api/v1/auth/register | no | Register |
| POST | /api/v1/auth/login | no | Login → {token, name, email, role} |
| GET | /api/v1/auth/me | Bearer | Current user |
| POST | /api/v1/auth/logout | Bearer | Logout (stateless) |
| POST | /api/auth/register | no | Compat prefix |
| POST | /api/auth/login | no | Compat prefix |
| POST | /api/v1/predict/quote | Bearer | Generate premium + risk |
| GET | /api/v1/predict/history | Bearer | Quote history |
| POST | /api/v1/claims | Bearer | Create claim |
| GET | /api/v1/claims | Bearer | List own claims |
| PATCH | /api/v1/claims/{id}/status | admin | Approve/reject |
| GET | /api/v1/admin/claims | admin | All claims |

## Authentication Flow
```
Open / → /login (full-page, no dashboard)
→ Enter email+password → Validate → Store token → Redirect /dashboard
→ Sidebar: Dashboard/Quotes/Claims/Admin + username + Logout
→ Logout → clear token → redirect /login → back button blocked → direct URL to /dashboard redirects to /login
```

## Testing
```powershell
cd health_insurance_ai\backend
pytest -q
# Manual:
# Register -> Login -> GET /api/v1/auth/me with Bearer token
```

## Docker
```powershell
docker-compose up --build
# backend:8000, mongodb:27017, frontend via npm run dev separately
```

## Screenshots
Login page (full-page, centered card), Register page, Dashboard (4 cards + sidebar navy), Quotes, Claims, Admin.

## Limitations & Next Steps
- Demo synthetic premium/risk models; not real underwriting
- In-memory fallback if MongoDB unreachable (data not persisted)
- Future: SHAP explanations, cohort clustering, anomaly Transformer, wearable integration

## License
Academic demo project.

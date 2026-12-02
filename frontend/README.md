# Frontend UI for Health Insurance AI

This frontend is a lightweight single-page app that demonstrates the backend APIs for:

- registration and login
- premium quote generation
- claim submission
- admin claim review

## Run locally

1. Start the backend API:
   ```powershell
   cd health_insurance_ai\backend
   ..\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload --port 8000
   ```

2. Serve the frontend:
   ```powershell
   cd health_insurance_ai\frontend
   python -m http.server 3000
   ```

3. Open in browser:
   http://127.0.0.1:3000

## Notes

- The browser expects the FastAPI API at http://127.0.0.1:8000.
- Register as an admin with the role field set to `admin` to access admin review actions.
- Claims are stored in MongoDB through the backend service layer.

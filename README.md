# SmartBiz – AI-Powered Visiting Card & Supplier Management System

SmartBiz is a single-admin, mobile-first Progressive Web App (PWA) and desktop supplier directory built to digitize 1,000+ physical visiting cards and search suppliers by company name, phone, GSTIN, city, or **materials & equipment supplied** (e.g., *motors*, *pumps*, *bearings*).

## Key Features
- **Single-Admin Security**:
  - Environment-backed admin login (`ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH`) via `flask create-admin`.
  - No registration, sign-up, or password-reset routes.
  - Rate-limited login (5 attempts/min/IP) with automatic temporary lockout, CSRF protection, and security headers.
- **Bulk-Optimized 3-Step Scanning Workflow**:
  - **Mobile**: Direct camera capture (`capture="environment"`), bottom navigation bar, 44px+ touch targets.
  - **Desktop**: Left sidebar, `getUserMedia` webcam with card-framing guide, drag-and-drop upload, side-by-side review.
  - **Client-Side Compression**: Resizes to max 1600px and sends `image/jpeg` (quality 0.85) Blobs in `FormData`.
  - **Bulk Mode & Fallback**: **Save & Scan Next**, **Save & View**, **Skip / Discard**, `"X cards scanned today"` counter, and automatic fallback to an empty manual-entry form (with images attached) if OCR fails.
- **Indian Card OCR & Material Suggestions**:
  - Lazy-loaded CPU-only EasyOCR behind `BaseOCREngine` (swappable for PaddleOCR).
  - Dual-pass OpenCV preprocessing (EXIF rotate, resize, grayscale, denoise, CLAHE, deskew, adaptive threshold).
  - Extracts primary & secondary contact persons + mobiles, landline, GSTIN (mod-36 checksum), email, website, address, city, state, PIN, categories, and suggests materials/equipment from the `materials` table and built-in synonyms.
- **Materials, Global Search & Export**:
  - Dedicated **Materials & Equipment** page (`/materials/`): view supplier counts, add, rename, merge duplicates, delete, and filter suppliers by material.
  - Fast global search (`tsvector` + `pg_trgm` GIN indexes, singular/plural matching, normalized phone digits, exact match ranking first).
  - Side-by-side duplicate detection (**Save Anyway**, **Update Existing Supplier**, **Cancel / Review**).
  - Streaming CSV and Pandas/OpenPyXL XLSX exports (all or filtered suppliers, including comma-separated materials and categories).

---

## Local Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Generate a password hash for `ADMIN_PASSWORD_HASH` in `.env`:
```powershell
python -c "from werkzeug.security import generate_password_hash; print(generate_password_hash('YourStrongPassword'))"
```

Initialize the database, seed categories & materials, create the admin user, and run:
```powershell
flask db upgrade
flask seed-defaults
flask create-admin
flask run
```

Test OCR standalone on a local image:
```powershell
python scripts/test_ocr.py path/to/front.jpg --back path/to/back.jpg
```

Run automated tests:
```powershell
python -m pytest -v
```

---

## Supabase Setup (PostgreSQL + Private Storage)

1. **Create a Supabase Project** at [supabase.com](https://supabase.com).
2. **Connection Pooler URL (`DATABASE_URL`)**:
   - Go to **Project Settings → Database → Connection String → URI**.
   - Select **Transaction** (port `6543`) or **Session** (port `5432`) **Connection Pooler**.
   - Append `?sslmode=require` to `DATABASE_URL`.
3. **Database Extensions**:
   - `flask db upgrade` automatically runs `CREATE EXTENSION IF NOT EXISTS pgcrypto;` and `CREATE EXTENSION IF NOT EXISTS pg_trgm;`, or you can execute [schema.sql](schema.sql) in the Supabase SQL Editor.
4. **Private Storage Bucket**:
   - Go to **Storage → New Bucket**.
   - Name: `visiting-cards`
   - **Public bucket**: **OFF** (keep it **Private**).
5. **Private Storage Policy**:
   - SmartBiz performs all uploads, deletions, and short-lived signed URL generation (`SUPABASE_SIGNED_URL_EXPIRY=300`) strictly on the server using `SUPABASE_SERVICE_ROLE_KEY`.
   - Do **not** add any `SELECT` policy for `anon` or `public` roles on `visiting-cards`.
   - Never expose `SUPABASE_SERVICE_ROLE_KEY` to client-side JS or commit `.env` to Git.

---

## GitHub Commands (`git init` → `push`)

```powershell
git add .
git status   # Verify .env, .venv, instance/, and .ocr_models/ are NOT listed
git commit -m "Initial SmartBiz production release"
git branch -M main
git remote add origin https://github.com/<your-username>/smartbiz.git
git push -u origin main
```

---

## Render Deployment Guide

SmartBiz includes [render.yaml](render.yaml):

1. Push your repository to GitHub.
2. In the Render Dashboard, click **New → Blueprint** and select your repository.
3. Render configures:
   - **Build Command**:
     ```bash
     pip install --upgrade pip && pip install -r requirements.txt && flask db upgrade && flask seed-defaults
     ```
   - **Start Command**:
     ```bash
     gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT
     ```
   - **Health Check Path**: `/health`
4. Set these environment variables in Render Dashboard:
   - `ADMIN_USERNAME`
   - `ADMIN_PASSWORD_HASH`
   - `DATABASE_URL` (Supabase Pooler URI with `?sslmode=require`)
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`
5. After the first deploy, open the Render Shell (or run locally against the prod `DATABASE_URL`) once:
   ```bash
   flask create-admin
   ```

---

## Post-Deploy Checklist

- [ ] `GET /health` returns HTTP `200` with `{"status": "ok", "database": "connected"}`.
- [ ] `GET /register` returns `404` (single-admin only).
- [ ] Admin login works with `ADMIN_USERNAME` and `ADMIN_PASSWORD_HASH`.
- [ ] HTTPS is active (required for webcam/mobile camera & PWA install).
- [ ] Scan front + back card → verify confidence badges & material suggestions → confirm save → verify signed-URL images on `/contacts/<id>`.
- [ ] Test OCR fallback by uploading a blank/blurry image → verify empty manual form opens with image attached.
- [ ] Search `"motor"` returns suppliers tagged with `Industrial Motors`.
- [ ] Duplicate warning shows side-by-side comparison with Save Anyway / Update Existing.
- [ ] Export CSV and XLSX work with comma-separated materials.
- [ ] PWA installs cleanly to phone home screen.

---

## Troubleshooting

- **Webcam disabled ("Camera requires HTTPS")**: `getUserMedia` requires `https://` or `http://localhost`. Use file upload on plain HTTP LAN IPs, or deploy on Render (HTTPS).
- **First scan takes 15–30 seconds**: EasyOCR lazy-loads its CPU model on the first `/scanner/extract` request per worker. Gunicorn `--timeout 180` prevents worker timeouts.
- **Database connection failure on Render**: Ensure `DATABASE_URL` uses the **Supabase Connection Pooler** host (IPv4-compatible) and ends with `?sslmode=require`.
- **Images fail to save or display**: Verify `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and that the `visiting-cards` bucket exists and is Private.

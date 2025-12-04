# 🚀 WheatDetect AI - Deployment Guide

## Quick Deploy Options

### ✅ Option 1: Render.com (Recommended - FREE!)

**Steps:**

1. **Push to GitHub** (if not already done):
   ```bash
   cd c:\project\wheatdetectai
   git init
   git add .
   git commit -m "Deploy WheatDetect AI demo"
   git remote add origin https://github.com/Suchitdas18/wheatdetectai.git
   git branch -M main
   git push -u origin main
   ```

2. **Deploy on Render:**
   - Go to https://render.com
   - Click "New +" → "Web Service"
   - Connect your GitHub account
   - Select `wheatdetectai` repository
   - Configure:
     - **Name:** `wheatdetect-ai`
     - **Environment:** `Python 3`
     - **Build Command:** (leave empty)
     - **Start Command:** `python simple_demo.py`
     - **Plan:** `Free`
   - Click "Create Web Service"
   - Wait 2-3 minutes for deployment

3. **Access your app:**
   - URL will be: `https://wheatdetect-ai.onrender.com`
   - (or whatever name you chose)

---

### ✅ Option 2: Railway.app (Also FREE!)

**Steps:**

1. **Push to GitHub** (if not already done)

2. **Deploy on Railway:**
   - Go to https://railway.app
   - Click "Start a New Project"
   - Select "Deploy from GitHub repo"
   - Choose `wheatdetectai`
   - Click "Deploy Now"
   - Railway auto-detects Python and runs `simple_demo.py`

3. **Get your URL:**
   - Click "Settings" → "Generate Domain"
   - Your app will be at: `https://your-app.up.railway.app`

---

### ✅ Option 3: PythonAnywhere (Good for beginners)

**Steps:**

1. **Sign up:**
   - Go to https://www.pythonanywhere.com
   - Create free account

2. **Upload code:**
   - Go to "Files" tab
   - Upload `simple_demo.py`

3. **Create web app:**
   - Go to "Web" tab
   - Click "Add a new web app"
   - Choose "Manual configuration" → Python 3.10
   - Set WSGI configuration to run `simple_demo.py`

4. **Access:**
   - URL: `https://yourusername.pythonanywhere.com`

---

### ✅ Option 4: Vercel (Fastest!)

**Steps:**

1. **Install Vercel CLI:**
   ```bash
   npm install -g vercel
   ```

2. **Deploy:**
   ```bash
   cd c:\project\wheatdetectai
   vercel
   ```

3. **Follow prompts:**
   - Login to Vercel
   - Confirm project settings
   - Wait for deployment

4. **Your URL:**
   - Vercel will give you: `https://wheatdetectai.vercel.app`

---

## 📋 Files Needed for Deployment

All required files are already created:

✅ `simple_demo.py` - Main application
✅ `Procfile` - Tells server how to run app
✅ `runtime.txt` - Python version
✅ `requirements-demo.txt` - Dependencies (none needed!)

---

## 🎯 Recommended: Render.com

**Why Render?**
- ✅ Completely FREE
- ✅ Auto-deploys from GitHub
- ✅ Easy setup (5 minutes)
- ✅ Always online
- ✅ SSL certificate included
- ✅ No credit card needed

---

## 🚀 Quick Deploy Command

```bash
# 1. Commit and push to GitHub
git add .
git commit -m "Ready for deployment"
git push origin main

# 2. Then go to render.com and click "New Web Service"
# 3. Connect GitHub and select your repo
# 4. Click "Create Web Service"
# Done! 🎉
```

---

## 🌐 After Deployment

Your app will be live at a public URL like:
- **Render:** `https://wheatdetect-ai.onrender.com`
- **Railway:** `https://wheatdetectai.up.railway.app`
- **Vercel:** `https://wheatdetectai.vercel.app`

Anyone in the world can:
- Upload wheat photos
- Get disease detection
- View treatment recommendations

---

## 🔧 Troubleshooting

**If deployment fails:**

1. Check that files are committed:
   ```bash
   git status
   git add .
   git commit -m "Fix deployment"
   git push
   ```

2. Check logs on deployment platform:
   - Render: Click "Logs" tab
   - Railway: Click "Deployments" → View logs

3. Verify Python version:
   - Check `runtime.txt` has `python-3.11.0`

---

## 📊 Monitoring Your App

**Render.com:**
- Dashboard shows: Visits, CPU usage, Memory
- Free tier sleeps after 15 min inactivity
- Wakes up automatically when visited

**Railway.app:**
- Shows: Requests, Response time, Errors
- Free tier: 500 hours/month

---

## 🎉 You're Done!

Once deployed, share your link:
```
🌾 Check out my WheatDetect AI app:
https://your-deployed-url.com

Upload a wheat photo and get instant disease detection!
```

---

**Need help?** Check platform-specific docs:
- Render: https://render.com/docs
- Railway: https://docs.railway.app
- Vercel: https://vercel.com/docs

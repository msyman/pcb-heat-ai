# Deployment Guide for PCB Heat AI

## Step 1: Install Git (if not already installed)

1. Download Git from: https://git-scm.com/download/win
2. Run the installer (use default settings)
3. Restart your terminal/VS Code

## Step 2: Create GitHub Repository

1. Go to https://github.com and sign in (or create account)
2. Click the "+" icon in top right → "New repository"
3. Repository name: `pcb-heat-ai`
4. Description: "AI-powered PCB thermal analysis tool"
5. Make it **Public** (required for free Streamlit deployment)
6. Don't initialize with README (we already have one)
7. Click "Create repository"

## Step 3: Push Your Code to GitHub

Open PowerShell in your project folder and run:

```bash
# Navigate to project
cd c:\Users\m\Desktop\pcb-heat-ai

# Initialize Git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: PCB Heat AI with multi-component support"

# Add GitHub remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/pcb-heat-ai.git

# Push to GitHub
git branch -M main
git push -u origin main
```

**Note**: You'll be prompted for GitHub credentials. Use your username and a Personal Access Token (not password).

### Creating Personal Access Token:
1. Go to: https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Name: "PCB Heat AI"
4. Select scopes: `repo` (all)
5. Generate and copy the token
6. Use this token as your password when pushing

## Step 4: Deploy on Streamlit Cloud

1. Go to: https://share.streamlit.io
2. Click "Sign in" → Use GitHub account
3. Click "New app"
4. Select:
   - **Repository**: YOUR_USERNAME/pcb-heat-ai
   - **Branch**: main
   - **Main file path**: app.py
5. Click "Deploy!"

**Deployment takes 2-5 minutes**. You'll get a URL like:
```
https://your-username-pcb-heat-ai.streamlit.app
```

## Step 5: Update Your README

Once deployed, edit README.md and replace:
```markdown
Visit the live demo: [pcb-heat-ai.streamlit.app](#)
```

With your actual URL:
```markdown
Visit the live demo: [your-app.streamlit.app](https://your-actual-url.streamlit.app)
```

Then push the update:
```bash
git add README.md
git commit -m "Add live demo URL"
git push
```

Streamlit will auto-redeploy within 1 minute.

## Troubleshooting

### Issue: "Module not found" error on Streamlit Cloud
**Solution**: Make sure `requirements.txt` contains all dependencies:
```
streamlit==1.51.0
torch==2.9.0
numpy==2.3.4
matplotlib==3.10.7
plotly==6.4.0
```

### Issue: App runs locally but crashes on Streamlit Cloud
**Solution**: Check Streamlit Cloud logs (click "Manage app" → "Logs")

### Issue: Model file too large for GitHub
**Solution**: If `heat_model.pth` > 100MB:
1. Use Git LFS: https://git-lfs.github.com
2. Or host model file separately (e.g., on Hugging Face Hub)

## Files Prepared for Deployment

✅ `requirements.txt` - Python dependencies
✅ `.gitignore` - Files to exclude from Git
✅ `README.md` - Project documentation
✅ `app.py` - Main application
✅ `train.py` - Training script
✅ `test.py` - Testing script
✅ `heat_model.pth` - Trained model

## Sharing Your App

Once deployed, share the URL:
- Twitter: "Built an AI-powered PCB thermal analysis tool! Try it: [URL]"
- LinkedIn: Post about your project
- Reddit: r/electronics, r/PrintedCircuitBoard, r/MachineLearning
- Hacker News: Submit as "Show HN"

## Next Steps

After deployment:
1. Monitor usage in Streamlit Cloud dashboard
2. Collect user feedback
3. Add Google Analytics (optional)
4. Consider upgrading to Streamlit Cloud paid tier if you get >100 daily users

---

**Need Help?**
- Streamlit Community: https://discuss.streamlit.io
- GitHub Issues: Open an issue in your repo

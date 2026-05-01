# 🚀 GPU Training on Google Colab (FREE)

## Super Simple Steps:

### 1. Push to GitHub
```bash
cd C:\Users\m\Desktop\pcb-heat-ai
git add .
git commit -m "Add GPU training notebook"
git push
```

### 2. Open in Colab
Go to: **https://colab.research.google.com/github/YOUR_USERNAME/pcb-heat-ai/blob/main/train_gpu.ipynb**

(Replace `YOUR_USERNAME` with your GitHub username)

### 3. Enable GPU
- Click: **Runtime → Change runtime type**
- Select: **GPU** (T4)
- Click: **Save**

### 4. Run Training
- Click: **Runtime → Run all**
- Wait ~5-10 minutes
- Training progress will show in the notebook

### 5. Download Model
The last cell will automatically download `runaway_model.pth` to your computer.

### 6. Copy Model Back
Move `runaway_model.pth` to your project folder:
```bash
C:\Users\m\Desktop\pcb-heat-ai\
```

## Done! 🎉
Now you can build the investor demo with the trained model.

---

## Alternative: Direct Upload Method

If you don't want to use GitHub:

1. Go to: https://colab.research.google.com
2. **File → Upload notebook** → Select `train_gpu.ipynb`
3. Upload files manually:
   - Click folder icon (left sidebar)
   - Upload `train_colab.py`
   - Upload `runaway_training_data.pkl`
4. Run the notebook (skip the git clone cell)

---

## Troubleshooting

**No GPU available?**
- Make sure you selected GPU in Runtime settings
- Free tier has usage limits - try again in a few hours

**Out of memory?**
- The dataset is large (1.35M samples)
- Try the small dataset: `runaway_train_small.pkl` (135K samples)
- Modify `train_colab.py` to load the small dataset instead

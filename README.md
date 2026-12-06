# Enterprise Backup Prediction System — Final Dashboard

Copy `app.py`, `auth.py`, and `requirements.txt` into your current FYP project folder.
Keep your existing `data/`, `artifacts/`, and `train_models.py` files.

Install:
```powershell
pip install -r requirements.txt
```

Final model run:
```powershell
python train_models.py --with-cv
```

Start dashboard:
```powershell
streamlit run app.py
```

Default login:
- Username: `admin`
- Password: `admin123`

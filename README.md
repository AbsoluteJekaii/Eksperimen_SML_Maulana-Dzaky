# Eksperimen_SML_Maulana-Dzaky

Eksperimen dan otomatisasi preprocessing dataset **Telco Customer Churn**.

```
telco_churn_raw.csv                      dataset mentah
preprocessing/
  Eksperimen_Maulana-Dzaky.ipynb         eksperimen manual (loading, EDA, preprocessing)
  automate_Maulana-Dzaky.py              preprocessing otomatis hasil konversi notebook
  telco_churn_preprocessing/             data siap latih (train.csv, test.csv, scaler, kolom fitur)
.github/workflows/preprocessing.yml      GitHub Actions: jalankan preprocessing lalu commit dataset terbaru
```

Jalankan lokal:

```
pip install pandas scikit-learn joblib
python preprocessing/automate_Maulana-Dzaky.py
```

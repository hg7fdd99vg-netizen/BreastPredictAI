# BreastPredict AI
YAZ332 – Makine Öğrenmesi Prensipleri dönem projesi. Eğitim amaçlı meme kitlesi sınıflandırması; klinik kullanım için değildir.

## Kurulum ve çalıştırma
Python 3 ve sanal ortam kullanın. Geliştirme Mac ortamında Python 3.15.2 ile başladı; başka ortamda bağımlılıkların uyumlu sürümlerini kurun. Model dosyasını aynı ortamda yeniden üretin.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eda.py
python preprocessing.py
python train_models.py
python make_report.py
python -m streamlit run app.py
```

Windows aktivasyon: `.venv\Scripts\activate`.

## Veri ve yöntem
UCI Breast Cancer Wisconsin (Diagnostic), scikit-learn paketinden yüklenir; kaynak: https://doi.org/10.24432/C5DW2B (CC BY 4.0). 569 örnek, 30 özellik, 0 benign / 1 malign. %80/%20 tabakalı ayrım; seed 42. Eğitim verisinde 5 katlı tabakalı CV, seçim ölçütü malign F1, eşitlik halinde duyarlılık ve ROC-AUC. Seçilen modelin bağımsız ayrılmış test bölümünde değerlendirilmesi. Uygulamada 30 sayısal girdi ya da eğitimden örnekler kullanılabilir.

`results/eda/`: EDA; `results/models/`: CV ve test çıktıları; `models/`: yerel eğitilmiş model; `rapor.pdf`: rapor. Model dosyası güvenilmeyen kaynaklardan yüklenmemelidir. Kullanılan araçlar raporda açıklanmıştır.

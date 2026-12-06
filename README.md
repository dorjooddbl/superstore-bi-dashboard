# Superstore Sales Dashboard

ШУТИС — "Бизнес өгөгдлийн шинжилгээ" хичээлийн багийн төсөл.
**Судалгааны асуулт:** Хямдрал, ангилал, бүс нутаг, хэрэглэгчийн сегмент нь орлого ба ашигт хэрхэн нөлөөлж байна вэ?

## Ажиллуулах

```bash
pip install -r requirements.txt
streamlit run app.py
```

Өөр CSV ашиглах бол: `SUPERSTORE_CSV=path/to/file.csv streamlit run app.py`.
Цэвэрлэгээг тусад нь ажиллуулах: `python -m src.cleaning`. Баярын өдрийг татах: `python -m src.external`.

## Бүтэц

```
app.py                 Streamlit апп (табууд, шүүлтүүр, KPI)
src/cleaning.py        Data understanding & preparation (алхам бүрийг баримтжуулсан)
src/metrics.py         KPI, чиг хандлага, хямдрал–ашиг, RFM, баярын нөлөө, insight
src/charts.py          Plotly графикууд (нэг палитр)
src/external.py        Nager.Date API (rate limit + cache)
data/raw/              Түүхий өгөгдөл (өөрчлөхгүй)
data/processed/        Цэвэрлэсэн өгөгдөл + cleaning_log.md
data/external/         holidays.csv
docs/                  methodology.md
notebooks/eda.ipynb    EDA
.streamlit/config.toml Өнгөний theme
```

## Табууд
Тойм · Бүтээгдэхүүн · Газарзүй · Хэрэглэгч · Баярын нөлөө · Арга зүй

## Өгөгдөл
Superstore нь Tableau-ийн **жишээ (синтетик)** өгөгдөл. Дэлгэрэнгүйг `docs/methodology.md`-ээс үзнэ үү.

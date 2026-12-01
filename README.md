# Лабораторна робота №3: Автоматизація збірки та розгортання ML-сервісу (CI/CD у GitHub Actions)

Проєкт реалізує **обов'язкове завдання базового рівня (розділ 2 методички)** для ML-сервісу класифікації голосових команд (`yes`, `no`, `up`, `down`) на базі датасету **Google Speech Commands v0.02** та архітектури **AudioCNN**.

Базовий однозадачний CI із ЛР №2 замінено на багатоетапний CI/CD/CT-пайплайн `.github/workflows/ml-pipeline.yml`:

```text
pull_request / push (main) / workflow_dispatch
                 │
                 ▼
  lint ──► train ──► verify ──► build-push
             │          │            │
             ▼          ▼            ▼
          артефакт   артефакт     образ у GHCR
          model      report       (лише push у main
                                   або ручний запуск
                                   з push_image=true)
```

---

## 1. Структура проєкту

```text
.
├── .github/
│   └── workflows/
│       └── ml-pipeline.yml    # Багатоетапний CI/CD/CT-пайплайн
├── src/                       # Код моделі та FastAPI-сервісу (data, model, train, evaluate, api)
├── scripts/
│   ├── verify_model.py        # Перевірка /predict на еталонних зразках із samples/expected.json
│   ├── benchmark.py           # Вимірювання latency (mean, p50, p95) -> JSON
│   └── make_report.py         # Формування metrics/summary.json та Markdown-звіту для Job Summary
├── samples/
│   ├── yes.wav, no.wav, up.wav, down.wav  # Еталонні зразки з тестової вибірки (не входять у train)
│   └── expected.json          # Очікувані класи для кожного еталонного зразка
├── requirements-train.txt     # Залежності для навчання (target: trainer)
├── requirements-api.txt       # Залежності для інференс-сервісу (target: runtime)
├── Dockerfile                 # Двоцільовий Dockerfile (trainer + runtime)
├── .dockerignore              # Без artifacts/ (щоб модель потрапляла в runtime), з виключенням data/
├── .gitignore                 # Містить artifacts/ і metrics/
└── README.md
```

---

## 2. Локальний запуск через Docker

### 2.1. Збірка образу для навчання та запуск навчання в контейнері
```bash
docker build --target trainer -t kws-trainer:local .
mkdir -p artifacts
docker run --rm -v "$PWD/artifacts:/artifacts" kws-trainer:local \
  --classes yes no up down --epochs 10 --seed 42 --out /artifacts | tee artifacts/train.log
```

### 2.2. Збірка runtime-образу та запуск інференс-сервісу
```bash
docker build --target runtime -t kws-api:local .
docker run -d --name kws -p 8000:8000 kws-api:local
```

### 2.3. Перевірка сервісу, еталонних зразків, latency та звіту
```bash
curl -sf http://localhost:8000/health
curl -sf http://localhost:8000/model-info
python scripts/verify_model.py --url http://localhost:8000 --expected samples/expected.json --out metrics/verify.json
python scripts/benchmark.py --url http://localhost:8000 --n 100 --warmup 10 --out metrics/latency.json
python scripts/make_report.py --metrics metrics/ --artifacts artifacts/ --out metrics/report.md
```

---

## 3. Запуск опублікованого образу з GHCR

```bash
docker pull ghcr.io/hileta86/lab2_integ/kws-api:latest
docker run -d --name kws-ghcr -p 8000:8000 ghcr.io/hileta86/lab2_integ/kws-api:latest
curl -sf http://localhost:8000/health
curl -sf http://localhost:8000/model-info
curl -sf -X POST -F "file=@samples/yes.wav" http://localhost:8000/predict
```

---

## 4. Тригери пайплайна (`ml-pipeline.yml`)

| Подія | Епохи (`EPOCHS`) | Поріг accuracy (`MIN_ACCURACY`) | Артефакти | Публікація в GHCR |
| --- | :---: | :---: | --- | :---: |
| `pull_request` у `main` | 2 | >= 70% | `model`, `report` + Job Summary | Ні |
| `push` у `main` | 10 | >= 85% | `model`, `report` + Job Summary | Так (`sha-<commit>`, `latest`) |
| `workflow_dispatch` | з UI (default `10`) | >= 85% | `model`, `report` + Job Summary | Якщо `push_image=true` |

---

## 5. ������ ������� ����

��� ���� `main` �������� ����'����� �������� ������� (`lint`, `train`, `verify`) ����� ������� Pull Request.

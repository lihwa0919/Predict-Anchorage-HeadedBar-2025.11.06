# Predict Anchorage Headed Bars

앵커리지(Anchorage) 헤드 바(Headed Bars)의 성능을 예측하는 머신러닝 및 딥러닝 모델 프로젝트입니다.

## 📋 목차
- [프로젝트 구조](#프로젝트-구조)
- [설치 방법](#설치-방법)
- [사용 방법](#사용-방법)
- [모델 설명](#모델-설명)
- [결과](#결과)

## 📁 프로젝트 구조

```
.
├── README.md
├── requirements.txt
├── config.py                          # 설정 파일
│
├── data/
│   ├── raw/                           # 원본 데이터
│   └── processed/                     # 전처리된 데이터
│
├── preprocessing/
│   └── make_dataset.py                # 데이터 전처리
│
├── hyperparameter_optimization/
│   ├── Optuna_Optimization.py         # Optuna 최적화
│   ├── GridSearchCV_Optimization.py   # GridSearchCV 최적화
│   └── results/                       # 최적화 결과
│
├── models/
│   ├── All_Models.py                  # 통합 모델 학습 (메인)
│   ├── Scale.py                       # 데이터 스케일링
│   └── ...                            # 기타 모델 파일들
│
├── utils/
│   ├── Export_results.py              # 예측 결과 내보내기
│   └── Calculate_metrics.py           # 성능 지표 계산
│
└── outputs/
    ├── trained_models/                # 학습된 모델 저장
    └── results/                       # 결과 파일 저장
```

## 🔧 설치 방법

### 1. 저장소 클론
```bash
git clone <repository-url>
cd <repository-name>
```

### 2. 가상환경 생성 (권장)
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. 필요한 패키지 설치
```bash
pip install -r requirements.txt
```

## 🚀 사용 방법

### 1. 설정 파일 수정
`config.py`에서 데이터 경로와 컬럼을 설정합니다.

### 2. 모델 학습
```bash
python models/All_Models.py
```

이 명령어는 다음을 수행합니다:
- ML 모델 학습 (Decision Tree, KNN, Random Forest, XGBoost, SVR)
- DNN 모델 학습
- 모든 모델 평가
- 결과 시각화 및 저장

### 3. 전체 데이터 예측 (선택사항)
```bash
python utils/Export_results.py
```

### 4. 성능 지표 계산 (선택사항)
```bash
python utils/Calculate_metrics.py
```

### 5. 하이퍼파라미터 최적화 (선택사항)
```bash
python hyperparameter_optimization/Optuna_Optimization.py
python hyperparameter_optimization/GridSearchCV_Optimization.py
```

## 🤖 모델 설명

### 머신러닝 모델
- **Decision Tree**: 의사결정나무 회귀
- **KNN**: K-최근접 이웃 회귀
- **Random Forest**: 랜덤 포레스트 회귀
- **XGBoost**: Extreme Gradient Boosting
- **SVR**: Support Vector Regression

### 딥러닝 모델
- **DNN (ANN_batch_4)**: 4개의 은닉층을 가진 신경망
  - 구조: Input → 51 → 14 → 61 → 74 → 1
  - Batch Normalization 및 ReLU 활성화 함수 사용

## 📊 결과

학습 결과는 `outputs/` 폴더에 저장됩니다:

- **trained_models/**: 학습된 모델 파일 (.pkl, .pt)
- **results/**:
  - 성능 비교 그래프 (PNG)
  - 예측 결과 엑셀 파일
  - 성능 지표 파일 (TXT, XLSX)

## 📈 성능 지표

모델 성능은 다음 지표로 평가됩니다:
- **RMSE** (Root Mean Squared Error)
- **R²** (결정계수)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)
- **COV** (Coefficient of Variation)

## 📝 라이선스

MIT License

## 👤 작성자

- Your Name

## 🙏 감사의 말

이 프로젝트는 [설명을 추가하세요] 연구의 일환으로 진행되었습니다.

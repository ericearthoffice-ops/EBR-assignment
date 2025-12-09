# Color Normalization Research for Colorectal Cancer Classification

연구 프로젝트: H&E 염색 대장암 조직 이미지의 색상 정규화 방법 비교

## 📋 프로젝트 개요

이 프로젝트는 대장암 조직 분류를 위한 색상 정규화 방법(Macenko, Reinhard, Vahadane)의 효과를 비교하는 연구입니다.

**가설**: 색상 정규화는 분류 정확도를 baseline 대비 5%p 이상 향상시킨다.

### 주요 사양
- **Dataset**: NCT-CRC-HE-100K-NONORM (100,000 학습) + CRC-VAL-HE-7K (7,180 검증)
- **Model**: ResNet18 (ImageNet pretrained)
- **Classes**: 9개 조직 타입 (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM)
- **Hardware**: RTX 3050 (4GB VRAM), 16GB RAM
- **Training Time**: ~132 시간 (4 methods × 50 epochs × ~40 min)

## 🗂️ 프로젝트 구조

```
color-norm-research/
├── config/                     # 설정 파일
│   ├── paths.py               # 데이터셋 경로
│   ├── model_config.py        # 학습 하이퍼파라미터
│   └── experiment_config.py   # 실험별 설정
│
├── src/                        # 소스 코드
│   ├── data/
│   │   ├── dataset.py         # CRCDataset (on-the-fly normalization)
│   │   └── transforms.py      # 데이터 증강
│   ├── models/
│   │   └── resnet.py          # ResNet18 분류기
│   ├── normalization/
│   │   └── normalizer.py      # TIAToolbox wrapper
│   ├── training/
│   │   ├── trainer.py         # Mixed precision training loop
│   │   └── metrics.py         # Accuracy, F1, Confusion Matrix
│   └── evaluation/
│       └── statistics.py      # McNemar's test & Cochran's Q
│
├── scripts/                    # 실행 스크립트
│   ├── 00_environment_check.py      # 환경 검증
│   ├── 01_select_target_image.py   # 정규화 타겟 이미지 선택
│   ├── 02_train_baseline.py        # Baseline 학습
│   ├── 03_train_macenko.py         # Macenko 학습
│   ├── 04_train_reinhard.py        # Reinhard 학습
│   ├── 05_train_vahadane.py        # Vahadane 학습
│   ├── 06_statistical_analysis.py  # 통계 분석 (Cochran's Q + McNemar + Effect Sizes)
│   ├── 10_error_analysis.py        # 오류 분석 (Hard Examples 시각화)
│   ├── 11_generate_report.py       # 보고서 생성
│   └── 12_eda_plots.py             # EDA 시각화 (t-SNE, RGB Hist)
│
├── experiments/                # 실험 결과
│   ├── baseline/
│   ├── macenko/
│   ├── reinhard/
│   └── vahadane/
│
├── results/                    # 최종 결과
│   ├── predictions/
│   ├── confusion_matrices/
│   ├── training_curves/
│   ├── statistical_tests/    # mcnemar_results.csv, omnibus_test.txt
│   ├── eda/                    # t-SNE, RGB Histograms
│   └── error_analysis/         # Hard Example Images
│
└── notebooks/                  # Jupyter 노트북

```

## 🚀 실행 방법

### 1. 환경 설정

**필수 조건:**
- Python 3.9-3.12
- CUDA-capable GPU (최소 4GB VRAM)
- PyTorch DLL 이슈 해결 필요 (학습 실행 전)

**가상환경 생성 및 패키지 설치:**
```bash
cd "d:\Visual Studio 2022\EBR 과제\color-norm-research"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**환경 검증:**
```bash
python scripts/00_environment_check.py
```

### 2. 데이터셋 준비

데이터셋 위치: `d:\Visual Studio 2022\EBR 과제\dataset\`

```
dataset/
├── NCT-CRC-HE-100K-NONORM/
│   └── NCT-CRC-HE-100K-NONORM/
│       ├── ADI/    # 10,407 images
│       ├── BACK/   # 10,566 images
│       ├── DEB/    # 11,512 images
│       ├── LYM/    # 11,557 images
│       ├── MUC/    #  8,896 images
│       ├── MUS/    # 13,536 images
│       ├── NORM/   #  8,763 images
│       ├── STR/    # 10,446 images
│       └── TUM/    # 14,317 images
│
└── CRC-VAL-HE-7K/
    └── CRC-VAL-HE-7K/
        ├── ADI/    # 1,338 images
        └── ... (9 classes)
```

### 3. 정규화 타겟 이미지 선택

```bash
python scripts/01_select_target_image.py
```

이 스크립트는:
- 각 클래스에서 100개 이미지 샘플링 (총 900개)
- 6D 색상 특성 계산 (mean_R, mean_G, mean_B, std_R, std_G, std_B)
- Median에 가장 가까운 이미지 선택
- `experiments/macenko/target_image.tif` 등에 저장

### 4. 모델 학습 (Week 3)

**⚠️ 중요: PyTorch DLL 이슈를 먼저 해결해야 합니다!**

해결 방법:
1. Visual C++ Redistributable 설치: https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist
2. 또는 PyTorch 재설치:
   ```bash
   pip uninstall torch torchvision
   pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
   ```

**Baseline (No Normalization) - ~33시간:**
```bash
python scripts/02_train_baseline.py
```

**Macenko Normalization - ~33시간:**
```bash
python scripts/03_train_macenko.py
```

**Reinhard Normalization - ~33시간:**
```bash
python scripts/04_train_reinhard.py
```

**Vahadane Normalization - ~33시간:**
```bash
python scripts/05_train_vahadane.py
```

학습 중 TensorBoard로 모니터링:
```bash
tensorboard --logdir experiments/
```

### 5. 통계 및 오류 분석 (Week 4)

**통계 분석:**
```bash
python scripts/06_statistical_analysis.py
```
- **Omnibus Test**: Cochran's Q test (전체 모델 간 유의차 검정)
- **Pairwise Comparison**: McNemar's test (Bonferroni correction) + **Cohen's h (Effect Size)**
- 결과 저장: `results/statistical_tests/`

**오류 분석 (Hard Examples):**
```bash
python scripts/10_error_analysis.py
```
- 모든 모델이 틀린 **Hard Examples** 추출 및 시각화 (원본 vs 정규화 + 예측)
- 모델 간 불일치(Disagreement) 케이스 분석
- 결과 저장: `results/error_analysis/`

**탐색적 데이터 분석 (EDA):**
```bash
python scripts/12_eda_plots.py
```
- **RGB Histogram**: 클래스/방법별 색상 분포 비교
- **t-SNE Color Space**: 정규화 전후 색공간 변화 및 클러스터링 시각화
- Representative Samples: 대표 이미지 Before/After 그리드
- 결과 저장: `results/eda/`

## 📊 주요 설계 결정

### 1. On-the-Fly Normalization
- **결정**: 학습 중 실시간 정규화 적용
- **이유**: 디스크 공간 절약 (300K 이미지 = ~60GB)
- **트레이드오프**: 학습 시간 5-10% 증가

### 2. Single Global Target Image
- **결정**: 모든 클래스에 대해 하나의 타겟 이미지 사용
- **이유**: 문헌 표준 (Macenko 2009, Reinhard 2001)
- **방법**: 900개 샘플의 median 색상 프로파일에 가장 가까운 이미지

### 3. Mixed Precision Training (FP16)
- **결정**: PyTorch AMP 사용
- **이유**: RTX 3050 4GB VRAM 제약
- **효과**: 메모리 사용량 40% 감소, 정확도 손실 무시 가능

### 4. Geometric Augmentation Only
- **결정**: 색상 증강 제외 (flip, rotation만 사용)
- **이유**: 색상 정규화가 독립 변수이므로 색상 증강 시 교란 발생

### 5. Class Imbalance Handling
- **결정**: Weighted cross-entropy loss
- **메트릭**: Macro F1-score (모든 클래스 동등하게 취급)

## 🔬 실험 설계

### 학습 하이퍼파라미터

```python
BATCH_SIZE = 32              # Mixed precision으로 4GB에 맞춤
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
OPTIMIZER = Adam
SCHEDULER = ReduceLROnPlateau (patience=5, factor=0.5)
EARLY_STOPPING = 10 epochs
```

### 평가 메트릭

- **Primary**: Overall Accuracy, Macro F1-Score
- **Secondary**: Per-class precision/recall, Cohen's Kappa
- **Statistical**:
    - Cochran's Q Test (Omnibus)
    - McNemar's test with Bonferroni correction (α=0.05/6=0.0083)
    - Effect Size (Cohen's h)

### 예상 결과

| Method   | Expected Accuracy | Macro F1 | vs Baseline p-value |
|----------|-------------------|----------|---------------------|
| Baseline | 85-90%            | 0.83-0.88| -                   |
| Macenko  | 90-93%            | 0.88-0.91| < 0.01 (significant)|
| Reinhard | 89-92%            | 0.87-0.90| < 0.01 (significant)|
| Vahadane | 88-91%            | 0.86-0.89| 0.01-0.05 (maybe)   |

## 🐛 알려진 이슈

### 1. PyTorch DLL Loading Error (WinError 1114)
- **증상**: `import torch` 시 DLL 초기화 실패
- **원인**: Windows 환경에서 C++ Redistributable 누락
- **해결**: Visual C++ Redistributable 2015-2022 설치

### 2. Vahadane Instability
- **증상**: Vahadane normalizer 생성 시 에러
- **원인**: scikit-learn > 0.23.0 호환성 문제
- **대안**: Vahadane 생략하고 Macenko/Reinhard만 진행

### 3. RAM Warning
- **증상**: 15.73 GB RAM (권장 16GB 미만)
- **영향**: 학습 중 시스템 느려질 수 있음
- **완화**: num_workers=4로 제한, 백그라운드 프로그램 종료

## 📈 모니터링

### TensorBoard

```bash
tensorboard --logdir experiments/
```

추적 메트릭:
- Train/Val Loss
- Train/Val Accuracy
- Validation F1-Score
- Learning Rate

### 체크포인트

각 실험 디렉토리에 저장:
- `best.pth`: 최고 validation F1 모델
- `latest.pth`: 최신 체크포인트 (재개용)
- `config.yaml`: 실험 설정 및 결과

## 📝 결과 파일

### predictions/
- `{method}_predictions.npz`: 예측 결과 (numpy 배열)

### confusion_matrices/
- `{method}_confusion_matrix.png`: 9×9 혼동 행렬

### statistical_tests/
- `mcnemar_results.csv`: 쌍별 McNemar 검정 결과 (Effect Size - Cohen's h 포함)
- `omnibus_test.txt`: Cochran's Q Test 결과
- `summary.csv`: 전체 메트릭 요약

### eda/
- `rgb_histograms.png`: 색상 분포
- `color_space_tsne.png`: t-SNE 시각화
- `normalization_comparison_matrix.png`: 대표 이미지 비교

### error_analysis/
- `hard_examples_viz/`: Hard Examples 시각화 이미지 (Hard Case)

## 🎯 성공 기준

**Minimum Success:**
- 4개 실험 모두 에러 없이 완료
- 각 방법에 대해 테스트 세트 accuracy와 F1-score 계산
- McNemar 검정에서 최소 1개 정규화 방법이 baseline보다 유의하게 우수 (p < 0.0083)

**Full Success:**
- 가설 검증: 최소 1개 정규화 방법이 accuracy를 5%p 이상 향상
- 통계적으로 유의한 방법 간 차이 발견
- 혼동 행렬 및 학습 곡선을 포함한 종합 보고서 작성

## 📚 참고 문헌

1. Macenko et al. (2009) "A method for normalizing histology slides for quantitative analysis"
2. Reinhard et al. (2001) "Color transfer between images"
3. Vahadane et al. (2016) "Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images"
4. Kather et al. (2016) "Multi-class texture analysis in colorectal cancer histology"

## 🤝 기여

이 프로젝트는 2025년 EBR 과제의 일환으로 작성되었습니다.

**Author**: 김재환 (2025191048)
**Advisor**: Claude Code (Anthropic)

## 📄 라이선스

This project is for educational and research purposes.

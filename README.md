# 페트병 오염도 검사 시스템 (Pet Bottle Contamination Detection)

## 📋 프로젝트 개요

이 프로젝트는 딥러닝을 사용하여 재활용 가능한 페트병의 오염도를 0~100% 범위로 자동 검측하는 시스템입니다.

**주요 기능:**
- 구글 이미지에서 페트병 사진 자동 크롤링
- 딥러닝 모델 학습 (EfficientNet, ResNet, Custom CNN)
- 업로드 이미지의 오염도 자동 판별 (0-100%)
- 신뢰도 기반 예측

---

## 🛠 환경 설정

### 1단계: Python 환경 설정

PyCharm에서 Python 3.9 이상의 가상환경을 생성하는 것을 권장합니다.

```bash
# PyCharm 터미널에서 실행
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 2단계: 필요한 패키지 설치

```bash
pip install -r requirements.txt
```

또는 개별 설치:

```bash
pip install tensorflow keras opencv-python numpy matplotlib scikit-learn pillow
pip install bing-image-downloader selenium
```

---

## 📁 프로젝트 구조

```
project_recycling/
├── data/
│   ├── clean/              # 깨끗한 페트병 이미지 (300개)
│   ├── dirty/              # 오염된 페트병 이미지 (300개)
│   └── processed/          # 전처리된 데이터 (자동 생성)
├── models/                 # 학습된 모델 저장 위치
├── test_images/            # 테스트 이미지 디렉토리
└── results/                # 예측 결과 저장 위치 (선택)
```

---

## 🚀 실행 순서

### STEP 1️⃣: 데이터 수집 (이미지 크롤링)

**방법 1: 자동 크롤링 (권장)**
```bash
python 01_crawling.py
```

**방법 2: 수동 다운로드**
1. 구글 이미지에서 "clean plastic bottle" 검색
2. 300개 다운로드하여 `project_recycling/data/clean/` 에 저장
3. "dirty plastic bottle" 검색
4. 300개 다운로드하여 `project_recycling/data/dirty/` 에 저장

### STEP 2️⃣: 데이터 전처리

```bash
python 02_preprocessing.py
```

**처리 내용:**
- 이미지를 224x224 크기로 정규화
- 깨끗한 이미지: 0-20% 오염도 레이블
- 오염된 이미지: 80-100% 오염도 레이블
- 80:10:10 비율로 훈련/검증/테스트 세트 분할

### STEP 3️⃣: 모델 학습

```bash
python 03_training.py
```

**모델 선택 옵션** (03_training.py에서 수정):
- `efficient`: EfficientNetB0 (빠름, 가벼움) ⭐ 권장
- `resnet`: ResNet50 (높은 정확도)
- `custom`: 커스텀 CNN (가장 가벼움)

**학습 시간:**
- EfficientNet: 30-40분
- ResNet: 40-60분
- Custom: 10-20분

**GPU 사용 시** (CUDA 설치되어 있으면 자동):
```bash
# GPU 사용 여부 확인
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### STEP 4️⃣: 모델 평가 및 예측

```bash
python 04_inference.py
```

또는 **개별 이미지 테스트:**

```python
from inference import ContaminationInference

# 모델 로드
inference = ContaminationInference(
    model_path="./project_recycling/models/contamination_model_efficient.h5"
)

# 단일 이미지 예측
contamination = inference.predict_contamination("image.jpg")
print(f"오염도: {contamination:.2f}%")

# 신뢰도와 함께 예측
result = inference.predict_with_confidence("image.jpg")
print(f"오염도: {result['contamination_level']:.2f}%")
print(f"신뢰도: {result['confidence']:.2f}%")

# 결과 시각화
inference.visualize_prediction("image.jpg", save_path="result.png")
```

---

## 🎯 메인 메뉴 실행

PyCharm에서 `main.py`를 실행하면 대화형 메뉴가 나타납니다:

```bash
python main.py
```

**메뉴 옵션:**
1. 데이터 수집 (이미지 크롤링)
2. 데이터 전처리
3. 모델 학습
4. 모델 평가 및 예측
5. 단일 이미지 테스트
6. 배치 이미지 테스트
7. 전체 파이프라인 실행 안내

---

## 📊 예상 성능

**EfficientNetB0 기반 모델:**
- MAE (평균 절대 오차): ±8-12%
- R² Score: 0.85-0.92
- 예측 시간: ~1초/이미지

**ResNet50 기반 모델:**
- MAE: ±6-10%
- R² Score: 0.88-0.95
- 예측 시간: ~1-2초/이미지

---

## 🔧 파일 설명

| 파일명 | 설명 |
|--------|------|
| `01_crawling.py` | 구글/Bing 이미지에서 페트병 사진 다운로드 |
| `02_preprocessing.py` | 이미지 크기 조정, 정규화, 레이블링 |
| `03_training.py` | 딥러닝 모델 학습 및 평가 |
| `04_inference.py` | 학습된 모델로 새로운 이미지 예측 |
| `main.py` | 대화형 메인 메뉴 |
| `requirements.txt` | 필요한 Python 패키지 목록 |

---

## 💡 팁 & 트러블슈팅

### GPU 메모리 부족 에러
```python
# 03_training.py 에서 batch_size 감소:
predictor.train(train_data, val_data, epochs=50, batch_size=16)  # 32 → 16
```

### 이미지 로드 실패
- 이미지 포맷 확인 (JPG, PNG, BMP, GIF 지원)
- 이미지 파일명에 특수문자 제거

### 모델 예측이 너무 느림
- EfficientNet 사용 (가장 빠름)
- 배치 예측 사용 (한 번에 여러 이미지 처리)

### 낮은 예측 정확도
- 더 많은 이미지 데이터 수집 (500-1000개)
- 모델을 ResNet50으로 변경
- 에포크 수 증가 (50 → 100)

---

## 📈 모델 개선 아이디어

1. **데이터 증대 (Data Augmentation)**
   - 회전, 노이즈, 조명 변화 추가
   
2. **클래스 가중치**
   - 불균형 데이터 처리
   
3. **앙상블 모델**
   - 여러 모델의 예측 결합
   
4. **더 많은 데이터**
   - 이미지 500-1000개로 확대
   
5. **실제 오염도 수동 레이블링**
   - 정확한 오염도% 직접 레이블링

---

## 📝 라이센스 및 참고

**참고 논문:**
- EfficientNet: https://arxiv.org/abs/1905.11946
- ResNet: https://arxiv.org/abs/1512.03385

---

## ❓ 자주 묻는 질문 (FAQ)

**Q: 모델 학습에 얼마나 오래 걸리나요?**
A: GPU 사용 시 30-60분, CPU 사용 시 2-4시간

**Q: GPU가 없으면 어떻게 하나요?**
A: CPU로도 학습 가능하지만 느립니다. Google Colab 무료 GPU 사용 권장

**Q: 더 정확한 모델을 만들려면?**
A: 더 많은 이미지 데이터(1000+ 개) 수집 또는 ResNet50 사용

**Q: 프로덕션 환경에서 사용하려면?**
A: Flask/Django 웹앱으로 배포 또는 모바일 앱 (TensorFlow Lite) 사용

---

## 📧 문제 발생 시

1. 에러 메시지 스크린샷 촬영
2. 사용 중인 OS, Python 버전 확인
3. `requirements.txt` 에 명시된 버전으로 패키지 재설치

---

**Happy Learning! 🎓**

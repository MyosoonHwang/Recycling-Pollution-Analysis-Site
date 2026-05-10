import os
import cv2
import numpy as np
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 한글 폰트 설정 (선택사항)
rcParams['font.family'] = 'DejaVu Sans'


class ContaminationInference:
    def __init__(self, model_path="./project_recycling/models/contamination_model_custom.keras", image_size=(224, 224)):
        self.model_path = model_path
        self.image_size = image_size
        self.model = None
        self.load_model()

    def load_model(self):
        """학습된 모델 로드"""
        if not os.path.exists(self.model_path):
            print(f"오류: 모델 파일을 찾을 수 없습니다: {self.model_path}")
            return False

        try:
            self.model = keras.models.load_model(self.model_path)
            print(f"모델 로드 완료: {self.model_path}")
            return True
        except Exception as e:
            print(f"모델 로드 중 오류: {e}")
            return False

    def preprocess_image(self, image_path):
        """이미지 전처리"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                print(f"오류: 이미지를 로드할 수 없습니다: {image_path}")
                return None

            # BGR을 RGB로 변환
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 이미지 크기 조정
            img = cv2.resize(img, self.image_size)

            # 정규화 (0-1 범위)
            img = img.astype(np.float32) / 255.0

            return img
        except Exception as e:
            print(f"이미지 전처리 중 오류: {e}")
            return None

    def predict_contamination(self, image_path):
        """단일 이미지의 오염도 예측"""
        if self.model is None:
            print("오류: 모델이 로드되지 않았습니다.")
            return None

        # 이미지 전처리
        img = self.preprocess_image(image_path)
        if img is None:
            return None

        # 배치 차원 추가
        img_batch = np.expand_dims(img, axis=0)

        # 예측 (0-1 범위)
        prediction_normalized = self.model.predict(img_batch, verbose=0)[0][0]

        # 0-100 범위로 변환
        contamination_level = prediction_normalized * 100.0

        return contamination_level

    def predict_batch(self, image_dir):
        """디렉토리의 모든 이미지에 대해 예측"""
        results = []
        image_files = [f for f in os.listdir(image_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]

        print(f"\n{len(image_files)}개의 이미지 처리 중...")

        for idx, filename in enumerate(image_files):
            image_path = os.path.join(image_dir, filename)
            contamination = self.predict_contamination(image_path)

            if contamination is not None:
                results.append({
                    'filename': filename,
                    'path': image_path,
                    'contamination_level': contamination
                })

                # 진행 상황 출력
                if (idx + 1) % 10 == 0 or idx == len(image_files) - 1:
                    print(f"  처리 완료: {idx + 1}/{len(image_files)}")

        return results

    def visualize_prediction(self, image_path, save_path=None):
        """예측 결과를 시각화"""
        contamination = self.predict_contamination(image_path)

        if contamination is None:
            return

        # 이미지 로드
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 시각화
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(img)

        # 제목 및 텍스트
        title = f"Contamination Level: {contamination:.2f}%"
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('off')

        # 오염도에 따른 색상 표시 (초록색: 깨끗함, 빨간색: 오염됨)
        if contamination < 33:
            status = "CLEAN (깨끗함)"
            color = 'green'
        elif contamination < 67:
            status = "MODERATE (보통)"
            color = 'orange'
        else:
            status = "DIRTY (오염됨)"
            color = 'red'

        # 상태 표시
        fig.text(0.5, 0.05, status, ha='center', fontsize=14,
                 fontweight='bold', color=color)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"결과 저장: {save_path}")

        plt.show()

    def predict_with_confidence(self, image_path):
        """신뢰도와 함께 예측 (모델 재실행으로 불확실성 추정)"""
        if self.model is None:
            print("오류: 모델이 로드되지 않았습니다.")
            return None

        img = self.preprocess_image(image_path)
        if img is None:
            return None

        # 여러 번 예측 (MC Dropout)
        predictions = []
        for _ in range(10):
            img_batch = np.expand_dims(img, axis=0)
            pred = self.model.predict(img_batch, verbose=0)[0][0] * 100.0
            predictions.append(pred)

        predictions = np.array(predictions)
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)

        return {
            'contamination_level': mean_pred,
            'std_deviation': std_pred,
            'confidence': 100 - std_pred  # 표준편차가 작을수록 신뢰도 높음
        }

    def print_result(self, contamination, filename="image"):
        """결과 출력"""
        print(f"\n{'=' * 50}")
        print(f"파일: {filename}")
        print(f"{'=' * 50}")
        print(f"오염도: {contamination:.2f}%")

        if contamination < 33:
            print(f"상태: ✓ CLEAN (깨끗함)")
        elif contamination < 67:
            print(f"상태: ~ MODERATE (보통)")
        else:
            print(f"상태: ✗ DIRTY (오염됨)")
        print(f"{'=' * 50}\n")


def main():
    """메인 함수"""
    print("=" * 60)
    print("재활용품 오염도 예측 시스템")
    print("=" * 60)

    # 모델 로드
    inference = ContaminationInference(
        model_path="./project_recycling/models/contamination_model_custom.keras"
    )

    if inference.model is None:
        print("모델을 로드할 수 없습니다. 먼저 모델을 학습해주세요.")
        return

    # 단일 이미지 예측
    print("\n[1] 단일 이미지 예측")
    test_image_path = "./test_image.jpg"  # 테스트 이미지 경로

    if os.path.exists(test_image_path):
        result = inference.predict_with_confidence(test_image_path)
        if result:
            print(f"\n파일: {test_image_path}")
            print(f"오염도: {result['contamination_level']:.2f}%")
            print(f"표준편차: {result['std_deviation']:.2f}")
            print(f"신뢰도: {result['confidence']:.2f}%")

            # 시각화
            inference.visualize_prediction(test_image_path,
                                           save_path="./prediction_result.png")
    else:
        print(f"테스트 이미지를 찾을 수 없습니다: {test_image_path}")
        print("이미지 경로를 수정해주세요.")

    # 배치 예측 (선택사항)
    print("\n[2] 배치 예측 (테스트 세트)")
    test_dir = "./test_images"  # 테스트 이미지 디렉토리

    if os.path.exists(test_dir):
        results = inference.predict_batch(test_dir)

        # 결과 출력
        print(f"\n총 {len(results)}개 이미지 처리 완료")
        print("\n상위 결과:")

        sorted_results = sorted(results, key=lambda x: x['contamination_level'], reverse=True)
        for idx, result in enumerate(sorted_results[:10]):
            print(f"{idx + 1}. {result['filename']}: {result['contamination_level']:.2f}%")


if __name__ == "__main__":
    main()
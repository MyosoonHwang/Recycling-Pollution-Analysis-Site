import sys

sys.path.append('.')

# 04_inference.py에서 클래스 import
import os
import cv2
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt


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

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.image_size)
            img = img.astype(np.float32) / 255.0

            return img
        except Exception as e:
            print(f"이미지 전처리 중 오류: {e}")
            return None

    def predict_contamination(self, image_path):
        """오염도 예측"""
        if self.model is None:
            print("오류: 모델이 로드되지 않았습니다.")
            return None

        img = self.preprocess_image(image_path)
        if img is None:
            return None

        img_batch = np.expand_dims(img, axis=0)
        prediction_normalized = self.model.predict(img_batch, verbose=0)[0][0]
        contamination_level = prediction_normalized * 100.0

        return contamination_level

    def predict_with_confidence(self, image_path):
        """신뢰도와 함께 예측"""
        if self.model is None:
            print("오류: 모델이 로드되지 않았습니다.")
            return None

        img = self.preprocess_image(image_path)
        if img is None:
            return None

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
            'confidence': 100 - std_pred
        }

    def visualize_prediction(self, image_path, save_path=None):
        """예측 결과 시각화"""
        contamination = self.predict_contamination(image_path)

        if contamination is None:
            return

        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(img)

        title = f"Contamination Level: {contamination:.2f}%"
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('off')

        if contamination < 33:
            status = "CLEAN (깨끗함)"
            color = 'green'
        elif contamination < 67:
            status = "MODERATE (보통)"
            color = 'orange'
        else:
            status = "DIRTY (오염됨)"
            color = 'red'

        fig.text(0.5, 0.05, status, ha='center', fontsize=14,
                 fontweight='bold', color=color)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"결과 저장: {save_path}")

        plt.show()


# 테스트 실행
if __name__ == "__main__":
    print("=" * 60)
    print("페트병 오염도 검사 - 빠른 테스트")
    print("=" * 60)

    # 모델 로드
    inference = ContaminationInference(
        model_path="./project_recycling/models/contamination_model_custom.keras"
    )

    if inference.model is not None:
        print("\n✓ 모델 로드 성공!\n")

        # bottle1.png 예측
        image_path = "bottle1.png"

        if os.path.exists(image_path):
            result = inference.predict_with_confidence(image_path)

            if result:
                print(f"파일: {image_path}")
                print(f"오염도: {result['contamination_level']:.2f}%")
                print(f"신뢰도: {result['confidence']:.2f}%")
                print(f"표준편차: {result['std_deviation']:.2f}")

                # 상태 판별
                contamination = result['contamination_level']
                if contamination < 33:
                    print("상태: ✓ CLEAN (깨끗함)")
                elif contamination < 67:
                    print("상태: ~ MODERATE (보통)")
                else:
                    print("상태: ✗ DIRTY (오염됨)")

                # 시각화
                print("\n시각화 중...")
                inference.visualize_prediction(image_path, save_path="result.png")
        else:
            print(f"오류: {image_path} 파일을 찾을 수 없습니다.")
            print("프로젝트 폴더에 bottle1.png 를 넣으세요.")
    else:
        print("모델 로드 실패")
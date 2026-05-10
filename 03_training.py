import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json


class ContaminationPredictor:
    def __init__(self, model_type="custom", processed_dir="./project_recycling/data/processed",
                 model_dir="./project_recycling/models"):
        self.model_type = model_type
        self.processed_dir = processed_dir
        self.model_dir = model_dir
        self.model = None
        self.history = None

        os.makedirs(self.model_dir, exist_ok=True)

    def load_dataset(self):
        """전처리된 데이터셋 로드"""
        print("데이터셋 로드 중...")

        X_train = np.load(os.path.join(self.processed_dir, "X_train.npy"))
        y_train = np.load(os.path.join(self.processed_dir, "y_train.npy"))
        X_val = np.load(os.path.join(self.processed_dir, "X_val.npy"))
        y_val = np.load(os.path.join(self.processed_dir, "y_val.npy"))
        X_test = np.load(os.path.join(self.processed_dir, "X_test.npy"))
        y_test = np.load(os.path.join(self.processed_dir, "y_test.npy"))

        print(f"로드 완료!")
        print(f"훈련: {X_train.shape}, 검증: {X_val.shape}, 테스트: {X_test.shape}")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def build_custom_model(self):
        """커스텀 CNN 모델 (가볍고 빠름)"""
        print("\n커스텀 CNN 모델 구축 중...")

        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),

            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),

            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])

        return model

    def build_model(self):
        """모델 구축"""
        if self.model_type == "custom":
            self.model = self.build_custom_model()
        else:
            print(f"모델 타입 '{self.model_type}'은 지원되지 않습니다. custom 모델을 사용합니다.")
            self.model = self.build_custom_model()

        # 모델 컴파일
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        print("\n모델 요약:")
        self.model.summary()

    def train(self, train_data, val_data, epochs=30, batch_size=32):
        """모델 학습"""
        print("\n" + "=" * 60)
        print("모델 학습 시작")
        print("=" * 60)

        X_train, y_train = train_data
        X_val, y_val = val_data

        # 콜백 설정
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.model_dir, 'best_model.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]

        # 학습 데이터를 0-1 범위로 정규화
        y_train_normalized = y_train / 100.0
        y_val_normalized = y_val / 100.0

        # 모델 학습
        self.history = self.model.fit(
            X_train, y_train_normalized,
            validation_data=(X_val, y_val_normalized),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        print("\n학습 완료!")

    def evaluate(self, test_data):
        """모델 평가"""
        print("\n" + "=" * 60)
        print("모델 평가")
        print("=" * 60)

        X_test, y_test = test_data
        y_test_normalized = y_test / 100.0

        # 예측
        y_pred_normalized = self.model.predict(X_test)
        y_pred = y_pred_normalized * 100.0  # 0-100 범위로 역변환

        # 메트릭 계산
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        print(f"\n평가 결과:")
        print(f"  MSE (Mean Squared Error): {mse:.4f}")
        print(f"  MAE (Mean Absolute Error): {mae:.4f}%")
        print(f"  RMSE (Root Mean Squared Error): {rmse:.4f}%")
        print(f"  R² Score: {r2:.4f}")

        # 일부 예측 결과 출력
        print(f"\n예측 샘플 (실제값 vs 예측값):")
        for i in range(min(10, len(y_test))):
            print(f"  실제: {float(y_test[i]):.2f}% -> 예측: {float(y_pred[i][0]):.2f}%")

        return {
            "mse": float(mse),
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2)
        }

    def plot_training_history(self):
        """학습 히스토리 그래프"""
        if self.history is None:
            print("학습 히스토리가 없습니다.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Loss 그래프
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # MAE 그래프
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.model_dir, 'training_history.png'), dpi=300)
        print(f"\n그래프 저장: {os.path.join(self.model_dir, 'training_history.png')}")
        plt.show()

    def save_model(self):
        """모델 저장"""
        # .keras 형식으로 저장 (권장)
        model_path = os.path.join(self.model_dir, f'contamination_model_{self.model_type}.keras')
        self.model.save(model_path)
        print(f"\n모델 저장 완료: {model_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("재활용품 오염도 예측 모델 학습")
    print("=" * 60)

    # 모델 타입: 'custom' (권장 - 가볍고 빠름)
    predictor = ContaminationPredictor(model_type="custom")

    # 데이터셋 로드
    train_data, val_data, test_data = predictor.load_dataset()

    # 모델 구축
    predictor.build_model()

    # 모델 학습
    predictor.train(train_data, val_data, epochs=50, batch_size=32)

    # 학습 히스토리 시각화
    predictor.plot_training_history()

    # 모델 평가
    metrics = predictor.evaluate(test_data)

    # 메트릭 저장
    with open(os.path.join(predictor.model_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    # 모델 저장
    predictor.save_model()

    print("\n" + "=" * 60)
    print("학습 완료!")
    print("=" * 60)
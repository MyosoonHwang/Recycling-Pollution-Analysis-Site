import os
import cv2
import numpy as np
from PIL import Image
import json
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    def __init__(self, data_dir="./project_recycling/data"):
        self.data_dir = data_dir
        self.clean_dir = os.path.join(data_dir, "clean")
        self.dirty_dir = os.path.join(data_dir, "dirty")
        self.processed_dir = os.path.join(data_dir, "processed")
        self.image_size = (224, 224)
        self.images = []
        self.labels = []

        os.makedirs(self.processed_dir, exist_ok=True)

    def load_and_preprocess_image(self, image_path, contamination_level):
        """이미지 로드 및 전처리"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                print(f"이미지 로드 실패: {image_path}")
                return None

            # BGR을 RGB로 변환
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 이미지 크기 조정
            img = cv2.resize(img, self.image_size)

            # 정규화 (0-1 범위로)
            img = img.astype(np.float32) / 255.0

            return img
        except Exception as e:
            print(f"이미지 처리 중 오류 ({image_path}): {e}")
            return None

    def process_contamination_levels(self):
        """
        깨끗한 이미지: 0-20% 오염도
        오염된 이미지: 80-100% 오염도
        """
        print("=" * 60)
        print("이미지 처리 중...")
        print("=" * 60)

        # 깨끗한 이미지 처리
        print("\n[1/2] 깨끗한 이미지 처리 중...")
        try:
            clean_files = [f for f in os.listdir(self.clean_dir)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]
        except FileNotFoundError:
            print(f"오류: {self.clean_dir} 폴더를 찾을 수 없습니다!")
            return None, None

        for idx, filename in enumerate(clean_files):
            image_path = os.path.join(self.clean_dir, filename)
            contamination_level = np.random.uniform(0, 20)

            img = self.load_and_preprocess_image(image_path, contamination_level)
            if img is not None:
                self.images.append(img)
                self.labels.append(contamination_level)

                if (idx + 1) % 5 == 0:
                    print(f"  처리 완료: {idx + 1}/{len(clean_files)}")

        # 오염된 이미지 처리
        print("\n[2/2] 오염된 이미지 처리 중...")
        try:
            dirty_files = [f for f in os.listdir(self.dirty_dir)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]
        except FileNotFoundError:
            print(f"오류: {self.dirty_dir} 폴더를 찾을 수 없습니다!")
            return None, None

        for idx, filename in enumerate(dirty_files):
            image_path = os.path.join(self.dirty_dir, filename)
            contamination_level = np.random.uniform(80, 100)

            img = self.load_and_preprocess_image(image_path, contamination_level)
            if img is not None:
                self.images.append(img)
                self.labels.append(contamination_level)

                if (idx + 1) % 5 == 0:
                    print(f"  처리 완료: {idx + 1}/{len(dirty_files)}")

        print(f"\n총 처리된 이미지: {len(self.images)}개")
        return np.array(self.images), np.array(self.labels)

    def split_dataset(self, images, labels, test_size=0.2, val_size=0.1):
        """데이터셋을 훈련/검증/테스트 세트로 분할"""
        print("\n데이터셋 분할 중...")

        X_train, X_test, y_train, y_test = train_test_split(
            images, labels, test_size=test_size, random_state=42
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size / (1 - test_size), random_state=42
        )

        print(f"훈련 세트: {len(X_train)}개")
        print(f"검증 세트: {len(X_val)}개")
        print(f"테스트 세트: {len(X_test)}개")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def save_dataset(self, datasets):
        """처리된 데이터셋 저장"""
        print("\n데이터셋 저장 중...")

        (X_train, y_train), (X_val, y_val), (X_test, y_test) = datasets

        np.save(os.path.join(self.processed_dir, "X_train.npy"), X_train)
        np.save(os.path.join(self.processed_dir, "y_train.npy"), y_train)
        np.save(os.path.join(self.processed_dir, "X_val.npy"), X_val)
        np.save(os.path.join(self.processed_dir, "y_val.npy"), y_val)
        np.save(os.path.join(self.processed_dir, "X_test.npy"), X_test)
        np.save(os.path.join(self.processed_dir, "y_test.npy"), y_test)

        print(f"데이터셋 저장 완료: {self.processed_dir}")

        stats = {
            "total_images": len(X_train) + len(X_val) + len(X_test),
            "train_count": len(X_train),
            "val_count": len(X_val),
            "test_count": len(X_test),
            "image_size": self.image_size,
            "contamination_range": "0-100%"
        }

        with open(os.path.join(self.processed_dir, "dataset_info.json"), "w") as f:
            json.dump(stats, f, indent=4)

        print(f"데이터셋 정보: {stats}")


if __name__ == "__main__":
    preprocessor = DataPreprocessor(data_dir="./project_recycling/data")

    images, labels = preprocessor.process_contamination_levels()

    if images is not None and labels is not None:
        datasets = preprocessor.split_dataset(images, labels)
        preprocessor.save_dataset(datasets)

        print("\n" + "=" * 60)
        print("전처리 완료!")
        print("=" * 60)
    else:
        print("\n오류: 이미지 처리 실패")
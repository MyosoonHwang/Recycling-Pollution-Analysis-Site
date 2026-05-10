import os
import sys
import subprocess
from pathlib import Path

class PetBottleContaminationApp:
    """페트병 오염도 검사 애플리케이션"""
    
    def __init__(self):
        self.project_dir = Path("./project_recycling")
        self.data_dir = self.project_dir / "data"
        self.models_dir = self.project_dir / "models"
        self.setup_directories()
    
    def setup_directories(self):
        """필요한 디렉토리 구조 생성"""
        (self.project_dir / "data" / "clean").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "data" / "dirty").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "models").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "test_images").mkdir(parents=True, exist_ok=True)
        print("✓ 디렉토리 구조 생성 완료")
    
    def display_menu(self):
        """메인 메뉴 표시"""
        print("\n" + "="*60)
        print("         페트병 오염도 검사 시스템")
        print("="*60)
        print("1. 데이터 수집 (이미지 크롤링)")
        print("2. 데이터 전처리")
        print("3. 모델 학습")
        print("4. 모델 평가 및 예측")
        print("5. 단일 이미지 테스트")
        print("6. 배치 이미지 테스트")
        print("7. 전체 파이프라인 실행")
        print("0. 종료")
        print("="*60)
        return input("선택 (0-7): ").strip()
    
    def run_option_1(self):
        """데이터 수집"""
        print("\n[1] 데이터 수집 (이미지 크롤링)")
        print("-" * 60)
        print("다음 명령어로 필요 패키지를 설치하세요:")
        print("pip install bing-image-downloader selenium")
        print("\n또는 다음과 같이 수동으로 진행하세요:")
        print("1. 구글 이미지에서 '깨끗한 페트병' 검색")
        print("2. 300개 다운로드하여 ./project_recycling/data/clean/ 에 저장")
        print("3. '오염된 페트병' 검색")
        print("4. 300개 다운로드하여 ./project_recycling/data/dirty/ 에 저장")
        print("-" * 60)
        
        # 간단한 크롤링 스크립트 제공
        crawl_script = """
# bing-image-downloader 사용 (권장)
from bing_image_downloader import bing_image_downloader

# 깨끗한 페트병
bing_image_downloader.download(
    "clean plastic bottle recycling container",
    limit=300,
    output_dir="project_recycling/data",
    adult_filter_off=True,
    force_replace=False,
    timeout=15
)

# 오염된 페트병
bing_image_downloader.download(
    "dirty contaminated plastic bottle trash",
    limit=300,
    output_dir="project_recycling/data",
    adult_filter_off=True,
    force_replace=False,
    timeout=15
)
"""
        print("\n크롤링 스크립트:")
        print(crawl_script)
    
    def run_option_2(self):
        """데이터 전처리"""
        print("\n[2] 데이터 전처리")
        print("-" * 60)
        print("이미지 크롤링을 완료한 후 다음 코드를 실행하세요:")
        print("""
# 02_preprocessing.py 실행
from preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(data_dir="./project_recycling/data")
images, labels = preprocessor.process_contamination_levels()
datasets = preprocessor.split_dataset(images, labels)
preprocessor.save_dataset(datasets)
""")
    
    def run_option_3(self):
        """모델 학습"""
        print("\n[3] 모델 학습")
        print("-" * 60)
        print("전처리를 완료한 후 다음 코드를 실행하세요:")
        print("""
# 03_training.py 실행
from training import ContaminationPredictor

predictor = ContaminationPredictor(
    model_type="efficient",
    processed_dir="./project_recycling/data/processed",
    model_dir="./project_recycling/models"
)

train_data, val_data, test_data = predictor.load_dataset()
predictor.build_model()
predictor.train(train_data, val_data, epochs=50, batch_size=32)
predictor.plot_training_history()
metrics = predictor.evaluate(test_data)
predictor.save_model()
""")
    
    def run_option_4(self):
        """모델 평가 및 예측"""
        print("\n[4] 모델 평가 및 예측")
        print("-" * 60)
        print("다음 코드로 모델을 평가할 수 있습니다:")
        print("""
# 04_inference.py 사용
from inference import ContaminationInference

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
""")
    
    def run_option_5(self):
        """단일 이미지 테스트"""
        print("\n[5] 단일 이미지 테스트")
        print("-" * 60)
        
        image_path = input("테스트할 이미지 경로를 입력하세요: ").strip()
        
        if not os.path.exists(image_path):
            print(f"오류: 파일을 찾을 수 없습니다: {image_path}")
            return
        
        try:
            from inference import ContaminationInference
            
            inference = ContaminationInference(
                model_path=str(self.models_dir / "contamination_model_efficient.h5")
            )
            
            if inference.model is None:
                print("모델을 찾을 수 없습니다. 먼저 모델을 학습해주세요.")
                return
            
            result = inference.predict_with_confidence(image_path)
            if result:
                print(f"\n결과:")
                print(f"  오염도: {result['contamination_level']:.2f}%")
                print(f"  신뢰도: {result['confidence']:.2f}%")
                
                if result['contamination_level'] < 33:
                    print(f"  상태: ✓ CLEAN (깨끗함)")
                elif result['contamination_level'] < 67:
                    print(f"  상태: ~ MODERATE (보통)")
                else:
                    print(f"  상태: ✗ DIRTY (오염됨)")
                
                # 시각화할지 선택
                visualize = input("\n결과를 시각화하시겠습니까? (y/n): ").lower()
                if visualize == 'y':
                    inference.visualize_prediction(image_path)
        
        except ImportError:
            print("필요한 모듈을 import할 수 없습니다.")
            print("실행 경로가 올바른지 확인하세요.")
    
    def run_option_6(self):
        """배치 이미지 테스트"""
        print("\n[6] 배치 이미지 테스트")
        print("-" * 60)
        
        test_dir = str(self.project_dir / "test_images")
        print(f"테스트 이미지 디렉토리: {test_dir}")
        print("이 디렉토리에 테스트할 이미지들을 넣으세요.")
        
        if not os.listdir(test_dir):
            print("경고: 테스트 이미지 디렉토리가 비어있습니다.")
            return
        
        try:
            from inference import ContaminationInference
            
            inference = ContaminationInference(
                model_path=str(self.models_dir / "contamination_model_efficient.h5")
            )
            
            if inference.model is None:
                print("모델을 찾을 수 없습니다.")
                return
            
            results = inference.predict_batch(test_dir)
            
            print(f"\n총 {len(results)}개 이미지 처리 완료")
            print("\n상위 10개 결과:")
            sorted_results = sorted(results, key=lambda x: x['contamination_level'], reverse=True)
            for idx, result in enumerate(sorted_results[:10]):
                contamination = result['contamination_level']
                status = "CLEAN" if contamination < 33 else ("MODERATE" if contamination < 67 else "DIRTY")
                print(f"{idx+1}. {result['filename']}: {contamination:.2f}% ({status})")
        
        except ImportError:
            print("필요한 모듈을 import할 수 없습니다.")
    
    def run_option_7(self):
        """전체 파이프라인 안내"""
        print("\n[7] 전체 파이프라인 실행 안내")
        print("="*60)
        print("""
전체 파이프라인 순서:

STEP 1: 환경 설정
  pip install tensorflow keras opencv-python numpy matplotlib scikit-learn pillow
  pip install bing-image-downloader selenium

STEP 2: 데이터 수집
  - 구글 이미지에서 '깨끗한 페트병' 300장 다운로드
  - project_recycling/data/clean/ 에 저장
  - 구글 이미지에서 '오염된 페트병' 300장 다운로드
  - project_recycling/data/dirty/ 에 저장

STEP 3: 전처리
  python 02_preprocessing.py

STEP 4: 모델 학습
  python 03_training.py
  (30-50분 소요될 수 있습니다)

STEP 5: 모델 테스트
  python 04_inference.py

STEP 6: 실제 사용
  테스트 이미지를 project_recycling/test_images/ 에 넣고 배치 테스트 실행
  
또는 개별 이미지 테스트:
  from inference import ContaminationInference
  inf = ContaminationInference()
  result = inf.predict_with_confidence("your_image.jpg")
  print(f"오염도: {result['contamination_level']:.2f}%")
""")
        print("="*60)
    
    def run(self):
        """애플리케이션 실행"""
        while True:
            choice = self.display_menu()
            
            if choice == "0":
                print("\n프로그램을 종료합니다.")
                break
            elif choice == "1":
                self.run_option_1()
            elif choice == "2":
                self.run_option_2()
            elif choice == "3":
                self.run_option_3()
            elif choice == "4":
                self.run_option_4()
            elif choice == "5":
                self.run_option_5()
            elif choice == "6":
                self.run_option_6()
            elif choice == "7":
                self.run_option_7()
            else:
                print("잘못된 선택입니다. 다시 시도하세요.")
            
            input("\nEnter를 눌러 계속하세요...")

if __name__ == "__main__":
    app = PetBottleContaminationApp()
    app.run()

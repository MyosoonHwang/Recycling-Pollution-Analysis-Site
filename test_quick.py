import cv2
import numpy as np
from PIL import Image
import os

def test_image_loading():
    """이미지 로드 테스트"""
    print("=" * 60)
    print("이미지 로드 테스트")
    print("=" * 60)
    
    # 테스트할 이미지 경로
    image_paths = [
        "bottle.jpg",
        "./bottle.jpg",
        "C:/Users/1/Downloads/bottle.jpg",
    ]
    
    for path in image_paths:
        print(f"\n경로 시도: {path}")
        
        if os.path.exists(path):
            try:
                img = cv2.imread(path)
                if img is not None:
                    print(f"✓ 성공! 이미지 크기: {img.shape}")
                    
                    # 이미지 정보 출력
                    height, width = img.shape[:2]
                    print(f"  너비: {width}, 높이: {height}")
                else:
                    print(f"✗ OpenCV로 로드 실패")
                    
                    # PIL로 시도
                    try:
                        img_pil = Image.open(path)
                        print(f"  PIL로는 로드 가능: {img_pil.format}, {img_pil.size}")
                    except:
                        print(f"  PIL로도 실패")
            except Exception as e:
                print(f"✗ 오류: {e}")
        else:
            print(f"✗ 파일을 찾을 수 없음")

def check_project_structure():
    """프로젝트 폴더 구조 확인"""
    print("\n" + "=" * 60)
    print("프로젝트 폴더 구조 확인")
    print("=" * 60)
    
    dirs_to_check = [
        "project_recycling/data/clean",
        "project_recycling/data/dirty",
        "project_recycling/data/processed",
        "project_recycling/models",
        "project_recycling/test_images"
    ]
    
    for dir_path in dirs_to_check:
        if os.path.exists(dir_path):
            files = os.listdir(dir_path)
            print(f"✓ {dir_path}: {len(files)}개 파일")
            
            # 처음 5개 파일 표시
            for file in files[:5]:
                print(f"    - {file}")
            if len(files) > 5:
                print(f"    ... 외 {len(files) - 5}개")
        else:
            print(f"✗ {dir_path}: 폴더 없음 (생성 필요)")

def get_current_working_directory():
    """현재 작업 디렉토리 확인"""
    print("\n" + "=" * 60)
    print("현재 작업 디렉토리")
    print("=" * 60)
    cwd = os.getcwd()
    print(f"위치: {cwd}")
    print(f"\n현재 폴더의 파일 목록:")
    files = os.listdir(cwd)
    for file in files[:10]:
        print(f"  - {file}")
    if len(files) > 10:
        print(f"  ... 외 {len(files) - 10}개")

if __name__ == "__main__":
    # 1. 작업 디렉토리 확인
    get_current_working_directory()
    
    # 2. 폴더 구조 확인
    check_project_structure()
    
    # 3. 이미지 로드 테스트
    test_image_loading()
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
    print("\n💡 팁:")
    print("1. 이미지를 프로젝트 폴더에 복사하세요")
    print("2. 파일 형식을 JPG 또는 PNG로 변환하세요")
    print("3. 파일 경로를 입력할 때 슬래시(/)를 사용하세요")

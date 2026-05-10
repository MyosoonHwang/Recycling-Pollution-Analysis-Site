import os
import shutil

print("=" * 60)
print("페트병 이미지 크롤링")
print("=" * 60)

print("""
자동 크롤링에 문제가 있으므로 수동 다운로드를 권장합니다.

[수동 다운로드 방법]

1단계: 구글 이미지에서 깨끗한 페트병 다운로드
   - 웹사이트: https://images.google.com
   - 검색어: clean plastic bottle recycling
   - 20-30개 이미지 우클릭 → "다른 이름으로 저장"
   - 저장 경로: project_recycling/data/clean/

2단계: 구글 이미지에서 오염된 페트병 다운로드
   - 검색어: dirty contaminated plastic bottle trash
   - 20-30개 이미지 우클릭 → "다른 이름으로 저장"
   - 저장 경로: project_recycling/data/dirty/

3단계: 확인
   python test_quick.py

[자동 크롤링 (대안)]

아래 코드를 Python 콘솔에서 실행:

from bing_image_downloader.downloader import Bing

# 깨끗한 페트병
bing = Bing(
    query_string="clean plastic bottle",
    limit=50,
    output_dir="dataset",
    adult_filter_off=True,
    force_replace=False,
    timeout=15
)
bing.download_and_save("project_recycling/data/clean")

# 오염된 페트병
bing = Bing(
    query_string="dirty plastic bottle trash",
    limit=50,
    output_dir="dataset",
    adult_filter_off=True,
    force_replace=False,
    timeout=15
)
bing.download_and_save("project_recycling/data/dirty")
""")

print("\n폴더 구조 확인:")
print(f"깨끗한 페트병 폴더: project_recycling/data/clean/")
print(f"오염된 페트병 폴더: project_recycling/data/dirty/")
print("\n이미지를 넣은 후 test_quick.py를 실행하세요!")
# 발표 자료 목록 (lab 방, 2026-11-04 실험)

경로는 이 파일(`rooms/lab/results/`) 기준입니다. `../recordings/`는 git에 올라가지 않는 개인 데이터(영상 포함)이니 따로 백업하세요.
영상은 모두 H.264 mp4라 PowerPoint, Keynote, 브라우저에서 바로 재생됩니다.

## 1. 개요

| 파일 | 내용 |
|---|---|
| [overview.png](overview.png) | 시스템 구성도: 스캔 → 트윈, 웹캠 → 보정 → 자세 → REBA → 트윈 재생, 조명 what-if, 가상 사용자 검증 |

## 2. 실험 공간과 디지털 트윈

| 파일 | 내용 |
|---|---|
| [../calib/aruco_frame.png](../calib/aruco_frame.png) | 실제 방(웹캠 시점, 마커 7개 부착) |
| [calibration/twin_webcam_view.jpg](calibration/twin_webcam_view.jpg) | 같은 카메라로 본 트윈(밤, 조명만) |
| [calibration/real_vs_twin.png](calibration/real_vs_twin.png) | 실제 vs 트윈: 바둑판 모자이크, 트윈 윤곽선을 실제 사진에 겹침(가구·벽 일치, 창문만 RoomPlan 오차) |
| [../usd/renders/](../usd/renders/) | 트윈 렌더(`overview.png`, `top.png`, `windowwall.png`, `doorwall.png`, 스캔을 겹친 `overview_scan.png`) |
| [../recon/topdown.png](../recon/topdown.png) | 스캔 평면도(일부만 스캔한 긴 공간을 사각형 방으로 닫음) |

## 3. 웹캠 보정

| 파일 | 내용 |
|---|---|
| [../calib/markers.png](../calib/markers.png) | 마커 배치 계획(평면도 + 웹캠 시점) |
| [../calib/markers_on_photo.jpg](../calib/markers_on_photo.jpg) | 사진 위에 표시한 부착 위치 안내 |
| [calibration/calibration_steps.png](calibration/calibration_steps.png) | 보정 단계: 마커 검출 → 방 직선 분류 → 방 모서리 일치 → 수치 |

핵심 수치는 다음과 같습니다.
- **카메라:** (3.33, −0.19, 2.28) m, 21.8° 아래를 향함. 막은 벽 뒤 19 cm 위치로, 실제 공간은 그쪽으로 이어집니다.
- **렌즈:** f 1143 px(수평 화각 80°), 주점 (995, 591), k1 −0.096
- **오차:** 재투영 1.15 px(마커 7개), 방 모서리 0.89 px, 방 직선 115개 중앙값 0.50 px
- **인쇄 크기 검증:** 보정이 추정한 마커 크기 190 mm = 자로 잰 크기 190 mm. 프린터가 95%로 축소 인쇄했어요.

## 4. 실험 프로토콜과 녹화

| 파일 | 내용 |
|---|---|
| [../protocols/](../protocols/) | 안내 녹화 6종(음성 안내, 단계, 하중) |
| `../recordings/20261104_*/` | 세션 12개(쓸 것: 041800, 042159(또는 042027), 042451, 042740, 043047, 043332) |
| [videos/live_demo_screencast.mp4](videos/live_demo_screencast.mp4) | 실험 중 화면 녹화(Isaac 실시간 스켈레톤 + 미리보기, 2–6번 세션, 15분) |

## 5. 자세 추정과 위치

| 파일 | 내용 |
|---|---|
| `videos/<세션>_<프로토콜>_webcam.mp4` | 웹캠 영상 + skeleton(부위별 부하 수준 색) + 방 테두리선 + 단계와 REBA |

위치 검증은 다음과 같습니다.
- **두 방법 비교:** 3D 자세를 방 좌표로 옮긴 위치와 발 픽셀을 바닥에 투영한 위치가 2–6 cm 안에서 일치합니다.
- **정답 위치:** 바닥 마커 위에 서는 단계에서 실제로는 마커보다 약 50 cm 뒤에 서 있어서, 줄자 정답 비교는 하지 못했습니다.

## 6. 자세 분석(REBA) 결과

| 파일 | 내용 |
|---|---|
| [postures/task_comparison.png](postures/task_comparison.png) | 같은 일, 다른 자세: 들기(허리 vs 무릎), 바닥 서랍(무릎 꿇기 vs 쪼그리기 vs 허리), 앉은 작업(타이핑 vs 휴대폰 vs 구부정), 손 뻗기 |
| [postures/task_risk.png](postures/task_risk.png) | 작업별 위험 수준 시간 비율과 REBA 중앙값 |
| [postures/tasks.csv](postures/tasks.csv) | 위 두 그림의 수치 |
| `../recordings/<세션>/analysis/report.png` | 세션별 리포트: 이동 경로(위험도 색), 과부하 위치, 부위별 각도, REBA |

작업별 REBA 중앙값(12 kg 상자, neutral 보정)입니다.

| REBA | 작업 |
|---|---|
| 1 | 서기, 걷기, 타이핑 |
| 3 | 휴대폰 보기, 창문 조작, 상자 옮기기·놓기 |
| 4 | 구부정한 자세, 옆으로 뻗기 |
| 6 | 머리 위 손 뻗기 |
| 7 | 허리 굽히기, 무릎 꿇기 |
| 8 | 쪼그려 앉기, 웅크리기, 상자 들고 허리 굽히기 |
| 9 | 상자 들기 |

토론할 점: 쪼그려 앉기(8)가 허리 굽히기(7)보다 REBA가 높습니다. REBA는 무릎을 깊게 굽히면 점수를 크게 주지만 허리 부하는 반영하지 않기 때문입니다.

방법 메모:
- **고정 오차 보정:** 웹캠 한 대로 내려다보면 생기는 고정 오차를 기준 자세에서 재서 뺐습니다(무릎 +21°/+16°, 목 +21°, 위팔 +12°/+7°, 몸통 −5°).
- **이름표 시간 정렬:** 음성 안내 지연(3–5초) 때문에 단계 이름표를 실제 동작 시점에 맞췄습니다(순서는 유지하는 강제 정렬).

## 7. 트윈 재생과 what-if

| 파일 | 내용 |
|---|---|
| `videos/<세션>_<프로토콜>.mp4` | **메인 데모**: 실제 웹캠 \| 트윈 웹캠 시점 \| 사람을 따라가는 트윈 카메라 \| REBA·부위별 부하 타임라인 |
| [../usd/renders/replay_top.png](../usd/renders/replay_top.png), [replay_top_moved_cabinet.png](../usd/renders/replay_top_moved_cabinet.png) | 트윈에서 서랍장을 옮긴 뒤 같은 기록을 다시 분석하면 과부하 위치가 바뀌고, 가상 사용자는 새 위치로 이동 |

추천 영상은 다음과 같습니다.
- `043332_6_story`: 연속 동작 데모
- `042159_2_lifting`: 허리 vs 무릎 들기
- `043047_5_floor`: 바닥 작업

## 8. 조명 what-if

| 파일 | 내용 |
|---|---|
| [videos/20261104_043332_6_story_lighting.mp4](videos/20261104_043332_6_story_lighting.mp4) | **같은 녹화, 6가지 조명**: 6_story 동작을 밤(녹화 당시) / 따뜻한 2700 K / 책상 위 조명 추가 / 낮 / 햇빛 왼쪽 / 햇빛 오른쪽 트윈에서 동시에 재생(3×2, 위쪽에 시간·단계·REBA). 밤 3종과 낮 3종은 각각 같은 노출 |
| [lighting/whatif_luminaire.png](lighting/whatif_luminaire.png) | **같은 시점에서 조명 바꾸기**: 크기(0.6×0.15 / 1.2×0.3 / 2.4×0.6 m, 같은 광속), 밝기(2000 / 4000 / 8000 lm), 색온도(2700 / 5000 / 6500 K). 밤, 하나의 노출이라 밝기·색 차이가 그대로 보임 |
| [lighting/whatif_daylight.png](lighting/whatif_daylight.png) | **같은 시점에서 창 밖 바꾸기**: 낮(북향 창 하늘빛) / 밤(조명만, 노출 +4 EV) / 남향 창 오전 10시(햇빛이 왼쪽에서) / 오후 3시(오른쪽에서) |
| `lighting/whatif_views/*.png` | 위 그림의 개별 장면(1600×900, 슬라이드에 한 장씩 넣기 좋음) |
| [lighting/variants.png](lighting/variants.png) | 조건 9개의 작업면 조도 지도(로그 척도, 500 lx 기준선, 별 = 실제 작업 자리) |
| [lighting/variants.csv](lighting/variants.csv) | 조건별 평균·최소·최대 조도, 균제도, 500 lx 이상 비율, 작업 자리 조도, 눈 휘도 |
| `lighting/<조건>/illuminance.png`, `luminance.png` | 조건별 조도 지도, 실제 작업 자리에 앉은 눈에서 본 휘도 |
| [lighting/real_vs_twin_luminance.png](lighting/real_vs_twin_luminance.png) | 같은 웹캠 시점에서 실제 방(HDR) vs 트윈의 밝기 분포. 상관 r = 0.61, 실제 창으로 보이는 밖의 빛은 트윈에 없음 |

| 조건 | 평균 조도 | 실제 작업 자리 조도 | 균제도 |
|---|---|---|---|
| 기준(북향 창, 10월 정오, 조명 켬) | 1520 lx | 1165 lx | 0.38 |
| 밤, 조명만 | 171 lx | **170 lx (500 미달)** | 0.28 |
| 밤 + 책상 위 조명 추가 | 357 lx | **692 lx (충족)** | 0.33 |
| 조명 끔(일광만) | 1349 lx | 995 lx | 0.39 |
| 창문 1.5배 | 1701 lx | 1339 lx | 0.39 |
| 남향 창, 정오 | 9946 lx(최대 37,249) | 2002 lx | 0.10 |
| 남향 창, 겨울 오전 9시 | 4379 lx | 2363 lx | 0.30 |
| 서향 창, 오후 4시 | 9449 lx | 2384 lx | 0.16 |
| 3000 K | 1521 lx(같음, 색만 다름) | 1166 lx | 0.38 |

메시지는 이렇습니다.
- **사람 × 조명:** 웹캠으로 찾은 실제 작업 자리의 조도로 설계안을 비교합니다. 밤에는 기준(500 lx)에 못 미치고 책상 위 조명 하나로 해결됩니다.
- **방향 what-if:** 창문 방향을 바꾸면 직사광 때문에 균제도가 0.10까지 떨어집니다. 실제로는 해 볼 수 없는 실험이고, 눈부심·블라인드 논의로 이어집니다.
- **가정값:** 조명기구 4000 lm, 반사율, 일광 수준은 가정값이라 절대값보다는 조건 간 비교에 의미가 있습니다.

## 9. 검증과 정량 요약

| 항목 | 값 |
|---|---|
| 보정 | 재투영 1.15 px, 방 모서리 0.89 px, 인쇄 크기 추정 190 mm = 실측 190 mm |
| 가상 사용자(정답 있음, 실제와 같은 웹캠 위치) | REBA 정확 일치 58%, ±1점 85%, 위험 수준 일치 72%. 과부하 이벤트 4/4 검출, 확정 오탐 0. 각도 평균 오차 몸통 3.0°, 목 6.4°, 위팔 4.7°, 무릎 8.7° |
| 위치 일관성 | 3D 자세 위치와 발 투영 위치 차이 2–6 cm |
| 처리 속도 | 자세 추정 26 fps(프레임당 10 ms, CPU). 녹화 중에는 Isaac과 화면 녹화를 함께 돌려 11–16 fps |
| 조명 계산 | 경로 추적, 렌더 단위 보정(cd/m²), 조건 9개 각 1분 내외(RTX 5070 노트북) |
| 실제 vs 트윈 밝기 | 같은 시점에서 밝기 분포 상관 r = 0.61 |

## 10. 한계와 다음 단계

- **카메라 한 대 자세 추정:** 가려진 관절은 추정값이고, 손목과 손잡이(coupling)는 볼 수 없어 REBA에서 중립으로 둡니다. 고정 오차는 기준 자세로 보정했습니다.
- **트윈의 가정값과 오차:** 창문이 RoomPlan 값이라 실제보다 10–15 cm 큽니다. 조명기구 광속과 반사율은 가정값입니다.
- **녹화 프로토콜:** 음성 안내가 끝난 뒤부터 단계 시간을 세도록 고치면 이름표 정렬이 필요 없습니다.

## 다시 만들기

```bash
.venv-pose/bin/python scripts/align_protocol.py --load-kg 12 && .venv-pose/bin/python scripts/analyze_session.py --calibrate-neutral
.venv-pose/bin/python scripts/analyze_session.py --all && .venv-pose/bin/python scripts/task_summary.py
./isaac_python.sh scripts/render_replay.py <세션 id>      # 세션마다 한 번씩
.venv-pose/bin/python scripts/make_videos.py <세션 id> ...
./isaac_python.sh scripts/render_replay.py --empty && .venv-pose/bin/python scripts/calibration_figure.py --twin rooms/lab/results/calibration/twin_webcam_view.jpg
./isaac_python.sh scripts/measure_light.py --variants --webcam-view
./isaac_python.sh scripts/render_whatif.py                 # 같은 시점 조명·일광 비교 그림
./isaac_python.sh scripts/render_replay.py 20261104_043332 --light night --views fixed --size 640x360   # 조명 조건마다
.venv-pose/bin/python scripts/make_lighting_video.py 20261104_043332                                   # 6가지 조명 영상
.venv-pose/bin/python scripts/compare_luminance.py rooms/lab/captures/20261104_040701_night_lights_on --twin rooms/lab/results/lighting/webcam_view_night.npy
.venv-pose/bin/python scripts/overview_figure.py
```

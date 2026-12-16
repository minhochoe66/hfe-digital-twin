# HFE Digital Twin

스캔한 실내 공간을 Isaac Sim 5.1 디지털 트윈으로 만들고, 조명 what-if 분석과 웹캠 기반 자세 분석(REBA)을 하는 코드.

## 환경

- Ubuntu, NVIDIA RTX GPU
- Isaac Sim 5.1
- Python 3.10, uv
- USB 웹캠 (Logitech BRIO 사용)

## 설치

```bash
# 스캔 처리용
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -r requirements-geo.txt

# 웹캠, 분석용
uv venv .venv-pose --python 3.10
uv pip install --python .venv-pose/bin/python -r requirements-pose.txt

# MediaPipe 모델
mkdir -p models
for m in full heavy; do
  curl -sSfL -o models/pose_landmarker_$m.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_$m/float16/latest/pose_landmarker_$m.task
done

# Isaac Sim 위치 (pip 설치는 ISAACSIM_VENV, standalone은 ISAACSIM_DIR)
export ISAACSIM_VENV=/path/to/isaacsim-venv
```

## 사용법

`python`으로 실행하는 스크립트는 `.venv-pose`를 켜고 실행. Isaac Sim이 필요한 스크립트는 `./isaac_python.sh`로 실행.

```bash
source .venv-pose/bin/activate
```

### 트윈

```bash
./launch_twin.sh                                                      # Isaac Sim에서 트윈 열기
./isaac_python.sh scripts/build_scene.py rooms/lab/scene/scene.json   # scene.json 수정 후 USD 재생성
./isaac_python.sh scripts/verify_scene.py rooms/lab/usd/room_twin.usd # 렌더 확인
python scripts/add_object.py chair --name chair_00 --at X Y --yaw 90  # 물체 추가
```

### 자세 분석

```bash
python scripts/plan_markers.py --size 0.2              # ArUco 마커 배치, 인쇄용 이미지 (100% 크기로 인쇄)
python scripts/calibrate_camera.py aruco --device 0    # 웹캠 보정
python scripts/pose_stream.py --device 0 --video       # 녹화, q로 종료
python scripts/pose_stream.py --device 0 --video --protocol rooms/lab/protocols/2_lifting.json   # 안내 녹화
python scripts/align_protocol.py
python scripts/analyze_session.py --calibrate-neutral  # 기준 자세 보정값
python scripts/analyze_session.py --all
python scripts/task_summary.py
python scripts/simulate_occupant.py                    # 가상 사용자, 녹화 없이 테스트할 때
```

### 조명

```bash
./isaac_python.sh scripts/measure_light.py --variants
./isaac_python.sh scripts/render_whatif.py
```

### 영상

```bash
./isaac_python.sh scripts/render_replay.py <session_id>
python scripts/make_videos.py <session_id>
```

### 스캔 처리

`.venv` 사용, `raw/`에 원본 스캔 필요. `scripts/recon/`의 fuse_stray, align_to_roomplan, box_room, detect_lights, extract_objects, make_scene 순으로 실행하고 build_scene. 인자는 각 스크립트 `--help` 참고.

### 테스트

```bash
python tests/test_body.py
python tests/test_ergonomics.py
python tests/test_occupant.py
./isaac_python.sh tests/isaac_control.py   # isaac_photometry, isaac_mocap, isaac_replay도 같은 방식
```

## 구조

```
hfetwin/    공용 모듈
scripts/    실행 스크립트 (recon/: 스캔 처리)
exts/       Isaac Sim 확장 (twin.control, twin.mocap)
rooms/      방별 데이터 (scene, usd, calib, protocols, results)
tests/
```

## 참고

- 방 선택은 `HFE_ROOM=pilot`처럼 지정, 기본값은 lab
- 녹화(recordings/), 원본 스캔(raw/, data/), 노출 사진(captures/), 영상은 저장소에 없음
- `rooms/lab/calib/camera.json`은 lab 방 웹캠 기준이라 다른 환경에서는 재보정 필요
- `--device`는 웹캠 번호 (/dev/videoN)
- 좌표계는 Z-up, 미터 단위, 바닥 z=0
- 결과물 목록은 `rooms/lab/results/INDEX.md`

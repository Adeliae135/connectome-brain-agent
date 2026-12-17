# Connectome Brain Agent

PyTorch 기반의 커넥톰에서 영감을 받은 실험용 에이전트 아키텍처입니다. 이 프로젝트는 생물학적 뇌의 구조와 기능을 일부 단순화해 모델링하며, 인간 커넥톰의 정확한 재현이나 범용 인공지능(AGI)을 주장하지 않습니다.

## 현재 구현

- 좌·우 반구별 top-k 전문가 라우팅과 signed E/I 연결 마스크
- 감마/세타 상태 업데이트, 단순화된 fast-weight 메모리
- 잠재 상태 전이 모델과 행동 후보 점수화
- 바이트 단위 언어 입출력
- 화면·카메라·오디오 입력의 결정적 랜덤 특징 투영(사전학습 인코더 아님)
- 신경발생/가지치기 실험 및 체크포인트 저장

## 데이터 출처와 한계

현재 저장소에 포함된 `data/empirical/*` 파일은 재현 가능한 예시용 합성 데이터입니다. HCP 또는 H01 원본 실측 데이터가 아닙니다. `data/empirical_connectome_generator.py`는 합성 예시를 생성합니다. 실제 데이터를 사용하려면 원본 출처, 라이선스, 전처리 및 영역 매핑을 확인한 후 별도로 가져와야 합니다.

## 실제 커넥톰 데이터 파이프라인

공개 데이터 기반 미시 커넥톰 수집·전처리·그래프 생성은 data/microconnectome/ 에 구현되어 있습니다. H01 인간 피질 EM 연결 자료를 미시 수준의 주 데이터로 사용하고, HCP 거시 연결 자료와 MICrONS 마우스 자료는 서로 다른 종·해상도의 별도 자료로 보존합니다.

설치: scipy는 희소 행렬 저장에 필요하고, Avro 파일을 읽을 때는 fastavro를 별도로 설치합니다.

자세한 수집 경로, 라이선스, 데이터 한계 및 실행 예시는 data/microconnectome/DATA_SOURCES.md와 data/microconnectome/README.md를 참고하세요. 아직 외부 데이터 원본을 내려받아 검증한 것은 아니며, 데이터 파일을 제공하면 명시한 필드 매핑으로 가져오는 단계입니다.

## 안전성

- 생성된 Python 코드는 실행하지 않습니다. 현재 코드 검증기는 제한된 정적 AST 검사일 뿐, 보안 샌드박스가 아닙니다.
- `MotorActionExecutor`는 모델이 만든 코드를 실행하지 않으며 실제 OS 제어 기능을 제공하지 않습니다.
- 센서 장치에 접근할 수 없으면 무작위 관측값 대신 0 임베딩을 반환합니다.
- 외부 웹 문서나 커뮤니티 게시물은 검증된 사실로 간주해서는 안 됩니다.

## 설치 및 실행

```bash
python -m pip install -r requirements.txt
python train_seed.py
python distill_from_llm.py
python main_agent.py
python chat_daemon.py --test
```

## 테스트

```bash
python -m pip install pytest
pytest -q
```

## 알려진 제한

- 바이트 토크나이저와 소규모 seed 코퍼스만으로 자연어 생성 품질을 기대할 수 없습니다.
- 현재 세계 모델은 아직 task feedback으로 학습되지 않은 MLP 후보 점수기이며 MCTS 구현이 아닙니다. 점수는 신뢰할 수 있는 행동 가치가 아닙니다.
- 감각 투영은 사전학습 SigLIP/Whisper를 대체하지 않습니다.
- 구조적 변경은 모델과 optimizer 파라미터 그룹을 동기화합니다. 체크포인트는 파라미터 이름 기준으로 optimizer 모멘텀을 복원하며, 새로 생성된 파라미터는 새 상태로 시작합니다.
- 외부 보상/정답 피드백이 없는 상태에서는 reward 기반 자기학습, proposer 학습, 자동 신경발생을 실행하지 않습니다.

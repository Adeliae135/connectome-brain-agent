# Connectome Brain Agent

뇌의 구조와 정보 처리 원리를 계산 가능한 모델로 연구하고, 장기적으로 생물학적으로 영감받은 신경 시뮬레이션을 언어 학습의 기반으로 발전시키는 실험 프로젝트입니다. 현재 코드는 연구용 프로토타입이며 인간 뇌의 완전한 재현이나 AGI를 주장하지 않습니다.

## 최종 연구 목표

1. 실측 뇌 데이터로 뉴런·시냅스 구조와 출처를 보존합니다.
2. 세포 유형, 뉴런 전기생리, 시냅스 전달 및 가소성을 모델링합니다.
3. 구조적 연결망 위에서 시간에 따른 뉴런 동역학을 시뮬레이션합니다.
4. 생물학적 학습 원리를 검증하고 언어 처리 과제로 확장합니다.

커넥톰 그래프만으로 뇌의 작동 원리가 완성되는 것은 아닙니다. 구조, 생리, 활동, 학습 데이터는 별도 근거와 provenance를 유지하며 단계적으로 연결합니다.

## 현재 구현

- 좌·우 반구별 top-k 전문가 라우팅과 signed E/I 연결 마스크
- 감마/세타 상태 업데이트, 단순화된 fast-weight 메모리
- 잠재 상태 전이 모델과 행동 후보 점수화
- 바이트 단위 언어 입출력
- 화면·카메라·오디오 입력의 결정적 랜덤 특징 투영(사전학습 인코더 아님)
- 신경발생/가지치기 실험 및 체크포인트 저장

이 기능들은 신경과학적 작동을 단순화한 프로토타입입니다. 실제 막전위·발화·시냅스 동역학을 실측 데이터로 보정한 생물학적 시뮬레이터와는 구분해야 합니다.

## 실제 커넥톰 데이터 파이프라인

`data/microconnectome/`에는 공개 H01 인간 피질 EM 연결 자료를 수집·검사·그래프화하는 파이프라인이 있습니다.

- H01 C3 Avro 스키마 기반 ingestion 및 원본 annotation 보존
- SQLite 기반 방향성 뉴런 연결 그래프와 품질 감사
- 시냅스 공간 밀도, 뉴런의 시냅스 위치 중심점 proxy 및 연결 분석
- 3D 공간 및 통합 시각화
- 그래프 위상 분석 기능은 PR #14에서 CI 검증 중

H01 C3는 약 1 mm³의 인간 피질 조직 샘플이지 전체 인간 뇌가 아닙니다. H01의 원본 정수형 synapse type은 검증된 E/I label이 아니므로 E/I 극성으로 추정하지 않습니다. 현재 뉴런 공간 중심점은 soma 또는 실제 morphology centroid가 아닌 관측된 시냅스 위치의 평균입니다.

기존 `data/empirical/*` 파일은 합성 예시이며 H01/HCP의 실측 데이터가 아닙니다. 실측 H01 데이터의 다운로드 및 bounded ingestion/품질 분석은 별도 파이프라인과 실행 기록으로 수행했습니다.

## Brain Data Registry

`data/brain_data_registry.json`은 뇌 기반 시뮬레이션에 필요한 데이터 출처를 종, 뇌 영역, 해상도, modality, 시간 정보, 라이선스 검토 상태, 시뮬레이터 활용 목적 및 통합 상태로 관리합니다.

`docs/BRAIN_DATA_REGISTRY.md`에 데이터 확보 전략과 과학적 데이터 관리 원칙이 있습니다.

레지스트리 검증 및 조회:

```bash
python -m data.brain_data_registry --validate-only
python -m data.brain_data_registry --summary
python -m data.brain_data_registry --species human --priority high
python -m data.brain_data_registry --modality electrophysiology
```

레지스트리 등록은 다운로드, 사용권 확보, 시뮬레이터 통합 또는 모델 학습 완료를 의미하지 않습니다. 각 데이터셋의 정확한 release/version과 라이선스를 확인한 뒤 별도 acquisition 기록을 남겨야 합니다.

## 설치 및 실행

```bash
python -m pip install -r requirements.txt
python train_seed.py
python distill_from_llm.py
python main_agent.py
python chat_daemon.py --test
```

커넥톰 파이프라인에서 Avro 입력을 처리하려면 `fastavro`, 희소 행렬 출력에는 `scipy`, Plotly 시각화에는 `plotly`가 필요합니다. 자세한 실행법은 `data/microconnectome/README.md`를 참고하세요.

## 테스트

```bash
python -m pip install pytest
pytest -q
```

## 과학적·기술적 한계

- H01 C3는 작은 인간 피질 샘플이며 whole-brain wiring diagram이 아닙니다.
- MICrONS는 생쥐 자료이며 인간 H01 데이터와 동일한 회로로 합치지 않습니다.
- HCP MRI 연결은 거시적 추정치이며 개별 시냅스 연결이 아닙니다.
- EM 구조 데이터만으로 막전위, 발화, 신경전달물질, 기능적 인과관계를 알 수 없습니다.
- 바이트 토크나이저와 소규모 seed 코퍼스만으로 자연어 생성 품질을 기대할 수 없습니다.
- 현재 세계 모델은 task feedback으로 학습되지 않은 MLP 후보 점수기이며 MCTS 구현이 아닙니다.
- 감각 투영은 사전학습 SigLIP/Whisper를 대체하지 않습니다.
- 외부 보상/정답 피드백이 없는 상태에서는 reward 기반 자기학습, proposer 학습, 자동 신경발생을 실행하지 않습니다.
- 생성된 Python 코드는 실행하지 않습니다. 현재 코드 검증기는 보안 샌드박스가 아닙니다.

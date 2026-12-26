# Connectome Brain Agent

뇌의 구조와 정보 처리 원리를 계산 가능한 모델로 연구하고, 장기적으로 **멀티모달·지속 학습·자율 행동을 갖춘 뇌 기반 범용 인공지능(AGI)에 도달하는 것**을 목표로 하는 실험 프로젝트입니다.

현재 코드는 연구용 프로토타입입니다. 인간 뇌의 완전한 재현이나 AGI 달성을 주장하지 않습니다. 뇌에서 영감을 얻은 구조는 연구 접근법이며, 범용 지능 여부는 새로운 과제와 환경에서의 독립적인 평가로 검증해야 합니다.

## 최종 연구 목표: Brain-Inspired AGI

시스템은 장기적으로 다음 능력을 통합하는 것을 목표로 합니다.

- **시각:** PC 화면, 카메라, 이미지 및 동영상 이해
- **청각:** 마이크 음성, PC 시스템/루프백 오디오, 환경음 이해
- **언어:** 텍스트와 음성의 의미 이해 및 생성
- **인지:** 주의, 기억, 연상, 추론, 예측, 개념 형성
- **학습:** 경험·피드백 기반 학습, 지속 학습, 지식 전이
- **에이전틱 행동:** 목표 설정, 계획, 도구 사용, PC 제어, 결과 검증 및 복구
- **범용성:** 학습하지 않은 문제와 새로운 환경에 적응

AGI에 대해 합의된 단일 공식 테스트는 없습니다. 따라서 프로젝트는 범용성, 전이 학습, 지속 학습, 추론, 멀티모달 접지, 장기 자율 작업, 불확실성 인식, 안전성을 포함한 평가 체계를 구축합니다.

전체 연구 단계와 종료 기준은 [Brain-Inspired AGI Research Roadmap](docs/AGI_ROADMAP.md), 코드 구조 변경 순서는 [Repository Refactoring Plan](docs/REFACTOR_PLAN.md)을 참고하세요. 2026-12-26 기준 실측 근거, 성능, 미달 기준, 영역별 후속 계획은 [Current Evidence and Integration Plan](docs/CURRENT_EVIDENCE_AND_INTEGRATION.md)에 정리되어 있습니다.

## 개발 원칙

1. 실측 생물학적 사실, 모델 가정, 공학적 근사, 검증되지 않은 가설을 구분합니다.
2. 커넥톰 구조만으로 뉴런 활동이나 지능이 설명된다고 가정하지 않습니다.
3. 데이터셋의 종·뇌 영역·공간 해상도·측정 방식·라이선스·출처를 보존합니다.
4. 모든 학습 메커니즘은 목적 함수, 피드백, 기준선, ablation, 검증 데이터로 평가합니다.
5. 외부 사전학습 모델은 기준선 또는 임시 어댑터로 활용할 수 있지만, 그 성능을 자체 뇌 기반 코어의 능력으로 오인하지 않습니다.
6. PC·카메라·마이크·시스템 오디오 및 외부 도구는 권한, 기록, 중단, 확인 절차를 갖춰야 합니다.

## 현재 구현 상태

현재 저장소에는 다음 연구 프로토타입이 있습니다.

- 좌·우 반구별 top-k 전문가 라우팅과 연결 prior (기본 모드는 검증된 파일·manifest를 요구하는 `empirical`; 합성 예시는 명시적인 `synthetic_demo` 전용)
- 뉴로모듈레이터 출력, 성상교세포 유사 context buffer, 해마 fast-weight memory
- 잠재 상태 전이 모델과 행동 후보 점수화
- 화면·카메라·마이크 입력 수집 및 시상 유사 modality gate
- 피드백이 제공된 경우에 한정한 기억 통합 및 전략/신경발생 실험 모듈
- 바이트 단위 언어 입출력 및 LLM distillation 유틸리티
- dry-run 기본값의 제한적인 행동 출력 인터페이스
- H01 C3 실제 데이터 처리, 품질 감사, 공간·위상 분석, soma ID 교차 확인 및 정확한 희소 연결 전달
- FlyWire v783 실제 연결 기반 33/129/257 뉴런 재귀 LIF 실험, PyTorch 참조 및 네이티브 CUDA/Metal 학습 커널
- 신경과학 데이터 출처 레지스트리

**중요한 한계:** 레거시 `perception/stream_capture.py`에는 결정적 랜덤 특징 placeholder가 남아 있지만, 기본 CLI/데몬 경로에서는 더 이상 사용하지 않습니다. 실제 감각 추론은 명시적으로 주입된 검증 가능한 인코더가 구성될 때까지 비활성화됩니다. 시각·음성 인코더의 학습·독립 평가와 마이크/시스템 오디오의 실제 장치별 검증은 아직 필요합니다. 세계 모델과 행동 점수기는 task feedback으로 충분히 학습·검증된 상태가 아니며, 실제 PC 자율 제어 기능이 완성된 것도 아닙니다. 생물학적 명칭을 사용한 모듈이 실제 생물학적 동등성을 입증하는 것은 아닙니다.

## 실제 커넥톰 데이터 파이프라인

`data/microconnectome/`에는 공개 H01 인간 피질 EM 연결 자료를 수집·검사·그래프화하는 파이프라인이 있습니다.

- H01 C3 Avro 스키마 기반 ingestion 및 원본 annotation 보존
- SQLite 기반 방향성 뉴런 연결 그래프와 품질 감사
- 시냅스 공간 밀도, 뉴런의 시냅스 위치 중심점 proxy 및 연결 분석
- 3D 공간 및 통합 시각화
- 디스크 기반 그래프 위상 분석

H01 C3는 약 1 mm³의 인간 피질 조직 샘플이지 전체 인간 뇌가 아닙니다. H01의 원본 정수형 synapse type은 검증된 E/I label이 아니므로 E/I 극성으로 추정하지 않습니다. 현재 뉴런 공간 중심점은 soma 또는 실제 morphology centroid가 아닌 관측된 시냅스 위치의 평균입니다.

`data/empirical/`에는 실측 연구의 요약과 연결 prior용 레거시 예시가 함께 존재합니다. 연결 prior는 기본 설정에서 실측 파일과 출처 manifest의 SHA-256 검증이 필요하며, `synthetic_demo`는 별도 생성 경로입니다. 현재 실제 인간 H01/HCP 전체 연결망이 기본 에이전트에 통합되었다고 해석하면 안 됩니다. 실측 H01 데이터의 다운로드 및 bounded ingestion/품질 분석은 별도 파이프라인과 실행 기록으로 수행했으며, 이를 에이전트 코어에 과학적으로 검증해 통합하는 작업은 아직 남아 있습니다.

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

기본 실행은 검증된 실측 connectome 파일과 manifest를 요구합니다. 실측 데이터 준비 전에는 아래 Daemon runtime의 명시적 `synthetic_demo` 경로를 개발용으로만 사용하세요.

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
- AGI 달성 여부는 단일 데모나 벤치마크로 선언하지 않으며, 독립적인 held-out 평가가 필요합니다.


## Daemon runtime

The always-on process coordinator is implemented under `runtime/`. It serializes model access, owns the asynchronous input queue, maintains explicit conversation temporal state, and saves checkpoints on shutdown. `chat_daemon.py` is retained as a compatibility entry point. The daemon deliberately serializes model calls. Cortical fast-memory, glial and router state are now explicit session-owned values; independent concurrent multi-session service is not established. Peer checkpoint averaging, web-to-weight imprinting, and unsupported online training are excluded from the daemon's critical path. See [Runtime Architecture](docs/RUNTIME_ARCHITECTURE.md).

Interactive daemon:

```bash
python chat_daemon.py
python chat_daemon.py --test
python chat_daemon.py --data-mode synthetic_demo  # development only
```

## Cross-platform runtime

The runtime utilities in [docs/CROSS_PLATFORM_RUNTIME.md](docs/CROSS_PLATFORM_RUNTIME.md)
provide CUDA → Apple MPS → CPU device selection, explicit accelerator validation,
portable state-dict checkpoints, and reproducibility metadata. CI covers Linux,
Windows, and Apple Silicon macOS; accelerator smoke tests use hardware available
on the runner and do not imply that every model operator is backend-compatible.


## Neural simulation backend strategy

Neural simulation uses backend-neutral reference contracts and measured native CUDA/Metal paths for selected workloads rather than forcing every
workload through one framework. PyTorch remains the reference and high-level
learning/cognition stack; specialized engines will be introduced only after
same-workload correctness and performance benchmarks.

- **PyTorch:** high-level learning, memory, reasoning, world models, and the
  portable reference implementation.
- **GeNN:** candidate NVIDIA CUDA engine for large point-neuron spiking networks
  and sparse synaptic event propagation.
- **Arbor:** candidate for morphology-aware, multi-compartment neuron models;
  CPU support is the initial Apple Silicon path, not an assumed Metal backend.
- **MLX:** candidate Apple Silicon array/learning backend and custom-kernel
  environment; it is not itself a dedicated spiking-neuron simulator.
- **Brian 2:** equation-first circuit prototyping and model validation, with
  optional generated-code/backend experiments.
- **NEST / NEURON-CoreNEURON:** specialized candidates for future distributed
  sparse networks and detailed electrophysiology, not mandatory dependencies.

The common Neural Runtime will define model, state, synapse, stimulus, event,
recording, device-capability, and checkpoint contracts. Backend selection will
be explicit and capability-based. Optional engines will not become core install
requirements until cross-platform packaging and tests are demonstrated.

See [Neural Runtime Backend Strategy](docs/NEURAL_RUNTIME_BACKENDS.md) for the
selection matrix, benchmark protocol, and staged integration plan. Actual GPU learning and fixed-weight rates, and the separate H01 CPU graph benchmark, are indexed in [Current Evidence](docs/CURRENT_EVIDENCE_AND_INTEGRATION.md).

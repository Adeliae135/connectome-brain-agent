# Connectome Brain Agent (Self-Evolving Multimodal Brain Architecture)

인간 두뇌의 거시(HCP)·미시(H01 6층 피질 + E/I 부호) 커넥톰 배선과 생물학적 동적 인지·자기 진화 메커니즘을 통합한 멀티모달 에이전틱 AI 프레임워크입니다.

## 디렉토리 구성
- data/: HCP 16영역 실측 토폴로지 & H01 층간 시냅스(흥분/억제 부호 포함) 생성기 및 로더
- core/: 좌·우뇌 비대칭 백본, 뇌량 통합, 감마·세타 다중 주기 SSM, 해마 Fast Weights, 소뇌 우회 경로, 잠재 세계 모델(MCTS), 기저핵 Go/No-Go 게이트, 아스트로사이트 버퍼, 부피 전달, UTF-8 바이트 언어 코어
- perception/ & effectors/: 화면·카메라·음성 시상(Thalamus) 스포트라이트 필터 및 운동 실행기
- evolution/: 수면 공고화(Fisher 메타가소성 + 항상성), 적대적 출제자-해결사 샌드박스(RLVR), 양반구 신경발생·가지치기, 다윈 자가 전략 진화, 집단 뇌 병합(Hive-Mind), 영구 체크포인트

## 빠른 시작 (Quick Start)
    pip install -r requirements.txt
    python train_seed.py
    python distill_from_llm.py
    python main_agent.py
    python chat_daemon.py

## 로컬 GPU 워크스테이션 체크리스트 (grep -rn "LOCAL-GPU TODO" .)
1. 감각 인코더 교체 (perception/stream_capture.py): MobileViT/SigLIP 및 Whisper 연결
2. 블록 희소 커널 가속 (core/connectome_moe.py): Triton Block-Sparse 커널 전환
3. 대규모 LLM 증류 (distill_from_llm.py): TEACHER_LLM 환경변수로 오픈소스 모델 지정 실행
4. 격리된 OS 제어 (effectors/action_executor.py): Docker 내부에서 dry_run=False 활성화

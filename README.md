
Connectome Brain Agent (Full-Stack Self-Evolving Architecture)

인간 두뇌의 해부학적 커넥톰 배선과 생물물리학적 인지·자기 진화 메커니즘을 통합한 멀티모달 에이전틱 AI 프레임워크입니다.

핵심 아키텍처 모듈

• data/connectome_loader.py & real_connectome_importer.py: HCP 거시 뇌 영역 그래프(Rich-club) + H01 미시 피질 나노 배선(32x32 Block-Sparse) 생성 및 외부 데이터 임포터
• core/connectome_moe.py: H01 수상돌기 분지 비선형성, E/I 균형, 시냅스 피로(Synaptic Depression) 기반 라우터
• core/brain_model.py: 좌·우뇌 비대칭 듀얼 백본, 뇌량(Corpus Callosum) 교차 통합, 아스트로사이트 전역 버퍼, 신경조절물질·대사 예산 제어
• core/dynamic_circuits.py: 해마 실시간 헤비안 가소성(Fast Weights) & 소뇌 고속 반사 경로(Cerebellum Fast-Track)
• core/world_model.py: 전대상피질(ACC) 갈등 감지 & 행동 전 잠재 세계 모델(Mental Replay) 미래 시뮬레이터
• perception/thalamus_gate.py & stream_capture.py: 화면·카메라·음성 3중 감각 스트림 수용 및 시상 스포트라이트 주의 필터
• evolution/: 적대적 출제자-해결사 샌드박스 검증(RLVR), 수면 기억 공고화 및 소뇌 증류(Metaplasticity 보호), 동적 전문가 증설(Neurogenesis)

실행 방법

bash pip install -r requirements.txt python main_agent.py 

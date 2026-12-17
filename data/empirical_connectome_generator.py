import os
import json
import numpy as np

def generate_synthetic_example_datasets(out_dir: str = "data/empirical"):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. HCP 스타일의 합성 거시 연결 행렬. 실제 HCP 측정 데이터가 아님.
    # 0-3: Prefrontal/Rich-Club Hubs, 4-7: Parietal/Default Mode, 8-11: Occipital(Visual), 12-15: Temporal(Audio/Lang)
    hcp = np.full((16, 16), 0.05, dtype=np.float32)
    # Rich-Club 허브 간 초강력 백본 연결
    hcp[0:4, 0:4] = 0.85
    # 감각 피질 -> 연합 피질 상향/하향 트랙
    hcp[8:12, 4:8] = 0.55
    hcp[4:8, 0:4] = 0.65
    hcp[12:16, 0:4] = 0.70
    # 좌우 대칭 및 거리 기반 지수 감쇠 반영
    for i in range(16):
        for j in range(16):
            if i == j:
                hcp[i, j] = 1.0
            elif abs(i - j) == 1:
                hcp[i, j] = max(hcp[i, j], 0.45)
    np.save(os.path.join(out_dir, "hcp_empirical_16.npy"), hcp)

    # 2. H01 스타일의 합성 층간 시냅스 그래프. 실제 H01 측정 데이터가 아님.
    # 피질 층 비율 (L1: 5%, L2/3: 33%, L4: 18%, L5: 24%, L6: 20%) -> 총 32개 블록에 매핑
    layer_bounds = [(0, 2), (2, 12), (12, 18), (18, 26), (26, 32)]
    # 표준 피질 정준 회로(Canonical Microcircuit): L4->L2/3, L2/3->L5, L5->L6, L6->L4 피드백
    canonical_prob = {
        (2, 1): 0.78,  # L4 -> L2/3
        (1, 3): 0.72,  # L2/3 -> L5
        (3, 4): 0.64,  # L5 -> L6
        (4, 2): 0.42,  # L6 -> L4 feedback
        (1, 1): 0.68,  # L2/3 recurrent
        (3, 3): 0.60,  # L5 recurrent
        (1, 0): 0.35,  # L2/3 -> L1 apical dendrite
    }

    edges = []
    block_size = 32
    for src_layer, (s_start, s_end) in enumerate(layer_bounds):
        for dst_layer, (d_start, d_end) in enumerate(layer_bounds):
            base_p = canonical_prob.get((src_layer, dst_layer), 0.08)
            for bi in range(s_start, s_end):
                for bj in range(d_start, d_end):
                    if rng.random() < base_p:
                        # 예시용 합성 분포: 99%는 1~3개 시냅스, 약 1%는 20~50개 초강력 다중 시냅스
                        syn_count = int(rng.integers(20, 50)) if rng.random() < 0.02 else int(rng.integers(1, 4))
                        edges.append({
                            "pre": int(bi * block_size),
                            "post": int(bj * block_size),
                            "synapses": syn_count,
                            "e_i_type": "inhibitory" if rng.random() < 0.20 else "excitatory"
                        })

    with open(os.path.join(out_dir, "h01_layered_synapses.json"), "w", encoding="utf-8") as f:
        json.dump(edges, f)

generate_empirical_datasets = generate_synthetic_example_datasets

if __name__ == "__main__":
    generate_synthetic_example_datasets()
    print("[Course B] Synthetic HCP-style & H01-style example datasets generated in data/empirical/")

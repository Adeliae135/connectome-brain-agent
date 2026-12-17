import os, torch
import torch.nn.functional as F
from main_agent import FullConnectomeAGIAgent
from evolution.persistence import BrainPersistenceManager
from evolution.neurogenesis import StructuralPlasticityManager

# [LOCAL-GPU TODO]: 로컬에서 pip install transformers 설치 후
# TEACHER_LLM=Qwen/Qwen2.5-Coder-1.5B-Instruct python distill_from_llm.py 실행

def load_teacher_samples(teacher_name: str = None) -> list:
    if teacher_name:
        try:
            from transformers import pipeline
            pipe = pipeline("text-generation", model=teacher_name, device_map="auto")
            prompts = ["파이썬 퀵소트 함수 작성:", "비동기 파일 읽기 코드:", "이진 탐색 구현:"]
            return [pipe(p, max_new_tokens=64)[0]["generated_text"] for p in prompts]
        except Exception as e:
            raise RuntimeError(f"Teacher model could not be loaded: {e}") from e
    return [
        "질문: 파이썬 두 수 덧셈 코드 -> def add(a, b): return a + b",
        "질문: 리스트 합계 코드 -> def total(arr): return sum(arr)",
        "목표: 화면 분석 후 파이썬 코드 생성 -> def solve(x): return x * 2",
    ]

def run_distillation(teacher_name: str = None, epochs: int = 20, lr: float = 2e-3):
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    persist = BrainPersistenceManager("checkpoints")
    neuro = StructuralPlasticityManager()
    persist.load_all(agent, neuro)
    samples = load_teacher_samples(teacher_name)
    opt = torch.optim.AdamW(agent.parameters(), lr=lr)
    persist.load_optimizer_state(agent, opt)
    agent.train()
    batches = [torch.tensor([agent.tokenizer.encode(s, False) + [agent.tokenizer.EOS_ID]], dtype=torch.long, device=dev) for s in samples]

    for ep in range(1, epochs + 1):
        tot = 0.0
        for seq in batches:
            opt.zero_grad()
            logits = agent.forward_language_logits(seq[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == 1:
            print(f"[Distill] Epoch {ep:02d}/{epochs} | Loss: {tot / len(batches):.4f}")

    agent.eval()
    persist.save_all(agent, optimizer=opt)
    print("[Distill] Saved to checkpoints/brain_state.pt")

if __name__ == "__main__":
    run_distillation(os.environ.get("TEACHER_LLM", None))

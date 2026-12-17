import torch
import torch.nn.functional as F
from main_agent import FullConnectomeAGIAgent
from evolution.persistence import BrainPersistenceManager
from evolution.neurogenesis import StructuralPlasticityManager

CORPUS = [
    "질문: 파이썬 두 수 덧셈 코드 -> def add(a, b): return a + b",
    "목표: 화면 분석 후 파이썬 코드 생성 -> def solve(x): return x * 2",
    "상태: 정상 확인 완료 -> status = 'OK'"
]

def train_seed(epochs: int = 35, lr: float = 3e-3):
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    persist = BrainPersistenceManager("checkpoints")
    neuro = StructuralPlasticityManager()
    persist.load_all(agent, neuro)
    opt = torch.optim.AdamW(agent.parameters(), lr=lr)
    persist.load_optimizer_state(agent, opt)
    agent.train()
    batches = [torch.tensor([agent.tokenizer.encode(t, False) + [agent.tokenizer.EOS_ID]], dtype=torch.long, device=dev) for t in CORPUS]

    print(f"[Course C] Seed Training on {dev}...")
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
        if ep % 7 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {tot / len(batches):.4f}")

    agent.eval()
    persist.save_all(agent, optimizer=opt)
    out, _, _ = agent.process_text_sequence("질문: 파이썬 두 수 덧셈 코드 -> ", max_new_bytes=32)
    print(f"[Trained Output] => '{out}'")

if __name__ == "__main__":
    train_seed()

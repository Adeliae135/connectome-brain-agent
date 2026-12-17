import os, yaml, torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.brain_model import NeuromodulatorAndMetabolism, HemisphericDualCortex
from core.dynamic_circuits import CerebellumFastTrack
from core.world_model import LatentWorldModelAndACC
from core.volume_transmission import VolumeTransmissionField
from core.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.tokenizer_io import UniversalByteTokenizer, LanguageCortexIO
from core.basal_ganglia import BasalGangliaGate
from perception.thalamus_gate import ThalamusAttentionGate
from perception.stream_capture import MultimodalStreamCapture
from effectors.action_executor import MotorActionExecutor
from evolution.sleep_consolidator import SleepConsolidator
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from evolution.strategy_evolver import DarwinianStrategyEvolver

def load_brain_config(path: str = "configs/brain_config.yaml") -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

class FullConnectomeAGIAgent(nn.Module):
    def __init__(self, hidden_dim: int = None, action_dim: int = 128, config_path: str = "configs/brain_config.yaml"):
        super().__init__()
        self.cfg = load_brain_config(config_path)
        m_cfg = self.cfg.get("model") or {}
        d_cfg = self.cfg.get("dynamics") or {}
        hidden_dim = hidden_dim or m_cfg.get("hidden_dim", 1024)
        num_experts = int(m_cfg.get("num_experts", 16))\n        top_k_experts = int(m_cfg.get("top_k_experts", 2))\n        block_size = int(m_cfg.get("block_size", 32))\n        b = ConnectomeGraphBuilder(num_regions=num_experts, hidden_dim=hidden_dim, block_size=block_size)
        self.cereb_thresh = d_cfg.get("cerebellum_confidence_thresh", 0.90)
        self.err_thresh = d_cfg.get("predictive_error_threshold", 0.35)
        self.max_loops = d_cfg.get("max_recurrent_loops", 3)

        self.tokenizer = UniversalByteTokenizer()
        self.lang_io = LanguageCortexIO(hidden_dim)
        self.oscillatory_ssm = MultiTimescaleOscillatorySSM(hidden_dim, theta_period=8)
        self.thalamus = ThalamusAttentionGate(hidden_dim)
        self.modulator = NeuromodulatorAndMetabolism(hidden_dim)
        self.cortex = HemisphericDualCortex(\n            hidden_dim,\n            num_experts,\n            b.build_hcp_macro_adjacency(),\n            b.build_h01_block_sparse_mask(),\n            top_k=top_k_experts,\n            fatigue_decay=float(d_cfg.get("synaptic_fatigue_decay", 0.85)),\n            memory_lr=float(d_cfg.get("hebbian_lr", 0.01)),\n        )
        self.volume_field = VolumeTransmissionField(hidden_dim)
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.world_model = LatentWorldModelAndACC(hidden_dim, action_dim)
        self.basal_ganglia = BasalGangliaGate(hidden_dim, action_dim, go_threshold=0.45)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward_language_logits(self, token_seq: torch.Tensor) -> torch.Tensor:
        ssm_out, _ = self.oscillatory_ssm(self.lang_io.embed_tokens(token_seq))
        bs, ts, d = ssm_out.shape
        fh = ssm_out.reshape(bs * ts, d)
        eg, fg, _ = self.modulator(fh)
        out = self.volume_field(self.cortex(fh, surprise=0.3, focus_gain=fg, explore_gain=eg))
        return self.lang_io.decode_logits(out).reshape(bs, ts, -1)

    def process_text_sequence(self, prompt: str, ssm_state=None, max_new_bytes: int = 32):
        dev = next(self.parameters()).device
        x_seq = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=dev)
        ssm_out, ssm_state = self.oscillatory_ssm(self.lang_io.embed_tokens(x_seq), ssm_state)
        h = ssm_out[:, -1, :]
        gen_ids = list()
        for _ in range(max_new_bytes):
            eg, fg, _ = self.modulator(h)
            ch = self.volume_field(self.cortex(h, surprise=0.3, focus_gain=fg, explore_gain=eg))
            nid = int(torch.argmax(self.lang_io.decode_logits(ch)[:, :259], dim=-1).item())
            if nid == self.tokenizer.EOS_ID:
                break
            if nid < 256:
                gen_ids.append(nid)
            h, ssm_state = self.oscillatory_ssm(self.lang_io.embed_tokens(torch.tensor([nid], device=dev)), ssm_state)
        return self.tokenizer.decode(gen_ids), h, ssm_state

    def step(self, s_emb, c_emb, a_emb, text_ctx=None, prev_s=None, prev_p=None, ssm_s=None):
        fused, _, surp = self.thalamus(s_emb, c_emb, a_emb, prev_s)
        if text_ctx is not None:
            fused = fused + 0.5 * text_ctx
        fused, ssm_s = self.oscillatory_ssm(fused, ssm_s)
        tot_surp = max(surp, self.world_model.compute_prediction_error(prev_p, fused))
        if tot_surp < 0.05:
            return None, fused, None, ssm_s, 0.0, "IDLE_SKIP"
        eg, fg, bg = self.modulator(fused)
        ca, conf = self.cerebellum(fused)
        if conf.mean().item() > self.cereb_thresh and tot_surp < self.err_thresh:
            pn, val = self.world_model.simulate_and_evaluate(fused, ca)
            return ca, fused, pn, ssm_s, val, "CEREBELLUM_FAST"
        loops = self.max_loops if (tot_surp > 0.65 and bg.mean().item() > 0.4) else 1
        h = fused
        for _ in range(loops):
            h = self.volume_field(self.cortex(h, surprise=tot_surp, focus_gain=fg, explore_gain=eg))
        branches = 4 if loops > 1 else 1
        act, pn, val = self.world_model.search_best_action(h, self.action_head, num_branches=branches)
        is_go, score = self.basal_ganglia.evaluate_gate(h, act, val)
        if not is_go:
            return None, h, pn, ssm_s, score, "BASAL_GANGLIA_NOGO"
        return act, h, pn, ssm_s, score, f"DUAL_CORTEX_GO(x{loops},b{branches})"

def run_main():
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    ev_cfg = agent.cfg.get("evolution") or {}
    neuro = StructuralPlasticityManager(\n        error_threshold=ev_cfg.get("neurogenesis_error_thresh", 0.65),\n        max_experts=ev_cfg.get("max_experts", 64),\n        min_experts=ev_cfg.get("min_experts", 4),\n    )
    persist = BrainPersistenceManager("checkpoints")
    evolver = DarwinianStrategyEvolver()
    dim = agent.lang_io.token_emb.embedding_dim
    sp = AdversarialSelfPlayEngine(dim).to(dev)
    sp.skill_library = persist.load_all(agent, neuro)

    sensors = MultimodalStreamCapture(dim, dev)
    eff = MotorActionExecutor(dry_run=True)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    persist.load_optimizer_state(agent, opt)
    sleep_eng = SleepConsolidator(agent, rigidity=ev_cfg.get("metaplasticity_rigidity", 0.92))

    prompt = "질문: 파이썬 두 수 덧셈 코드 -> "
    reply, t_ctx, ssm_s = agent.process_text_sequence(prompt, max_new_bytes=28)
    print(f"[Brain Output] '{prompt}' => {repr(reply)}")
    sp.auto_synthesize_from_reply(reply)

    buf = list()
    ps, pp = None, None
    wl = type("W", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})()
    wr = type("W", (), {"experts": agent.cortex.right_experts, "router": agent.cortex.right_router})()
    for t in range(4):
        s, c, a = sensors.read_all()
        act, ps, pp, ssm_s, val, mode = agent.step(s, c, a, t_ctx, ps, pp, ssm_s)
        print(f"Tick {t:02d} | {mode} | Score: {val:.3f} | {eff.execute(act, sp.skill_library)}")
        if act is not None:
            buf.append((ps.detach(), act.detach(), val))

    neuro.maybe_prune_expert(wl, optimizer=opt)
    neuro.maybe_prune_expert(wr, optimizer=opt)
    avg_r = sum(item[2] for item in buf) / max(len(buf), 1)
    ct, et = evolver.evolve_step(agent, avg_r)
    sleep_eng.consolidate(buf, opt)
    persist.save_all(agent, sp.skill_library, optimizer=opt)
    print(f"[Saved] L/R Experts: {len(agent.cortex.left_experts)}/{len(agent.cortex.right_experts)} | Thresh: ({ct:.2f}, {et:.2f})")

if __name__ == "__main__":
    run_main()

import re, json, random, urllib.request, urllib.parse
import torch
import torch.nn.functional as F

class AutonomousWebForager:
    TECH_SEEDS = ["Python_(programming_language)", "Connectome", "Artificial_general_intelligence", "Neuroplasticity"]
    SOCIAL_SUBREDDITS = ["CasualConversation", "AskReddit", "korea"]
    SPAM_PATTERNS = re.compile(r"(#협찬|#광고|bit\.ly|무료\s*증정|구독과\s*좋아요|충격|실화냐)", re.IGNORECASE)

    def __init__(self, max_chars: int = 750):
        self.max_chars = max_chars
        self.visited = set()
        self.curiosity_queue = list(self.TECH_SEEDS)
        self.youtube_ids = list()

    def _http_get_json(self, url: str, timeout: int = 3):
        req = urllib.request.Request(url, headers={"User-Agent": "ConnectomeBrainAgent/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))

    def _clean_text(self, text: str) -> str:
        text = self.SPAM_PATTERNS.sub("", text)
        text = re.sub(r"(#\S+\s*){3,}", "", text)
        return re.sub(r"\s+", " ", text).strip()[:self.max_chars]

    def _fetch_wiki(self, topic: str, lang: str = "ko") -> str:
        base = "https://" + f"{lang}.wikipedia.org/api/rest_v1/page/summary/"
        try:
            data = self._http_get_json(base + urllib.parse.quote(topic.replace(" ", "_")))
            return self._clean_text(data.get("extract", ""))
        except Exception:
            return ""

    def _fetch_reddit_search(self, query: str) -> str:
        base = "https://" + "https://reddit.com"
        try:
            data = self._http_get_json(base + urllib.parse.quote(query))
            posts = data.get("data", {}).get("children", [])
            texts = [p["data"].get("title", "") + " " + p["data"].get("selftext", "") for p in posts]
            merged = " ".join(t for t in texts if len(t.strip()) > 30)
            return self._clean_text(merged)
        except Exception:
            return ""

    def verify_and_score(self, primary_text: str, secondary_text: str, has_wiki: bool) -> tuple[bool, float]:
        """다중 출처 교차 대조(Triangulation)로 진위 여부 및 신뢰도 점수 산출"""
        if not primary_text or self.SPAM_PATTERNS.search(primary_text):
            return False, 0.05
        if has_wiki and secondary_text:
            p_words = set(re.findall(r"[가-힣A-Za-z]{2,10}", primary_text.lower()))
            s_words = set(re.findall(r"[가-힣A-Za-z]{2,10}", secondary_text.lower()))
            overlap = len(p_words & s_words)
            if overlap >= 2:
                return True, 0.95  # 백과사전 + 외부 커뮤니티 교차 검증 일치 (최고 신뢰도)
        if has_wiki:
            return True, 0.85
        return False, 0.25  # 백과사전 근거 없는 단일 SNS 글 -> 사실(좌뇌) 학습 차단, 말투(우뇌)만 참고

    def active_curiosity_hunt(self, trigger_text: str, surprise: float, agent, optimizer, sleep_eng) -> str:
        """호기심(놀람 >= 0.40) 발동 시 대기하지 않고 즉시 웹 다중 소스를 자율 탐색해 뇌에 흡수"""
        if surprise < 0.40:
            return ""
        candidates = [w for w in re.findall(r"[가-힣A-Za-z]{2,15}", trigger_text) if w not in self.visited]
        if not candidates:
            return ""

        target = max(candidates, key=len)
        self.visited.add(target)

        # 1. 한국어/영문 위키 + 커뮤니티 동시 자율 탐색
        wiki_txt = self._fetch_wiki(target, "ko") or self._fetch_wiki(target, "en")
        social_txt = self._fetch_reddit_search(target)
        is_fact, trust = self.verify_and_score(wiki_txt or social_txt, social_txt if wiki_txt else "", bool(wiki_txt))

        combined = self._clean_text(f"{target}: {wiki_txt} {social_txt}")
        if len(combined) >= 30 and trust >= 0.20:
            self._imprint_knowledge(combined, is_fact, trust, agent, optimizer, sleep_eng)
            # 탐색 중 발견한 새로운 개념을 다음 자율 탐색 큐로 연쇄 확장
            new_terms = [w for w in re.findall(r"\b[A-Z][a-z]{4,14}\b|[가-힣]{3,8}", combined) if w not in self.visited]
            for nt in random.sample(new_terms, min(2, len(new_terms))):
                if len(self.curiosity_queue) < 60:
                    self.curiosity_queue.insert(0, nt)
            return f"[Curiosity-Hunt: '{target}' 자율 탐색 완료 (신뢰도:{trust:.2f}, 사실검증:{is_fact})]"
        return ""

    def _imprint_knowledge(self, text: str, is_verified_fact: bool, trust: float, agent, optimizer, sleep_eng):
        dev = next(agent.parameters()).device
        ids = agent.tokenizer.encode(text, add_special_tokens=False)[:512] + [agent.tokenizer.EOS_ID]
        seq = torch.tensor([ids], dtype=torch.long, device=dev)

        frozen = list(agent.cortex.left_experts.parameters()) if not is_verified_fact else list()
        for p in frozen:
            p.requires_grad_(False)

        agent.train()
        optimizer.zero_grad()
        logits = agent.forward_language_logits(seq[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1)) * trust
        if loss.item() > 0.10:
            loss.backward()
            for name, param in agent.named_parameters():
                if param.grad is not None and name in sleep_eng.importance_mask:
                    mask = sleep_eng.importance_mask[name]
                    if mask.shape == param.shape:
                        param.grad *= (1.0 - sleep_eng.rigidity * mask)
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()

        for p in frozen:
            p.requires_grad_(True)
        agent.eval()

    def digest_into_brain(self, agent, optimizer, sleep_consolidator) -> int:
        """유휴 시간에도 호기심 큐에 쌓인 다음 주제를 스스로 꺼내 연쇄 탐색"""
        if not self.curiosity_queue:
            self.curiosity_queue = list(self.TECH_SEEDS)
        topic = self.curiosity_queue.pop(0)
        log = self.active_curiosity_hunt(topic, surprise=0.75, agent=agent, optimizer=optimizer, sleep_eng=sleep_consolidator)
        return len(log)

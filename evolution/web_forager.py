import json
import random
import re
import urllib.parse
import urllib.request


class AutonomousWebForager:
    TECH_SEEDS = [
        "Python_(programming_language)",
        "Connectome",
        "Artificial_general_intelligence",
        "Neuroplasticity",
    ]
    SPAM_PATTERNS = re.compile(
        r"(#협찬|#광고|bit\\.ly|무료\\s*증정|구독과\\s*좋아요|충격|실화냐)",
        re.IGNORECASE,
    )

    def __init__(self, max_chars: int = 750):
        self.max_chars = int(max_chars)
        self.visited = set()
        self.curiosity_queue = list(self.TECH_SEEDS)
        self.youtube_ids = []

    def _http_get_json(self, url: str, timeout: int = 5):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "ConnectomeBrainAgent/2.1 (research prototype)"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _clean_text(self, text: str) -> str:
        text = self.SPAM_PATTERNS.sub("", str(text))
        text = re.sub(r"(#\\S+\\s*){3,}", "", text)
        return re.sub(r"\\s+", " ", text).strip()[: self.max_chars]

    def _fetch_wiki(self, topic: str, lang: str = "ko") -> str:
        url = (
            f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/"
            + urllib.parse.quote(topic.replace(" ", "_"), safe="")
        )
        try:
            data = self._http_get_json(url)
            return self._clean_text(data.get("extract", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return ""

    def _fetch_reddit_search(self, query: str) -> str:
        # Reddit's public search endpoint requires the query as a URL parameter.
        url = "https://www.reddit.com/search.json?" + urllib.parse.urlencode(
            {"q": query, "limit": 10, "sort": "relevance"}
        )
        try:
            data = self._http_get_json(url)
            posts = data.get("data", {}).get("children", [])
            texts = []
            for post in posts:
                item = post.get("data", {})
                title = item.get("title", "")
                body = item.get("selftext", "")
                if len((title + " " + body).strip()) > 30:
                    texts.append(title + " " + body)
            return self._clean_text(" ".join(texts))
        except (OSError, ValueError, KeyError, TypeError):
            return ""

    def verify_and_score(
        self,
        primary_text: str,
        secondary_text: str,
        has_wiki: bool,
    ) -> tuple[bool, float]:
        """Return a conservative *evidence availability* score, not truth verification.

        Lexical overlap between Wikipedia and forum posts is not fact checking.
        No source combination in this lightweight fetcher is sufficient to
        authorize autonomous gradient updates.
        """
        del secondary_text
        if not primary_text or self.SPAM_PATTERNS.search(primary_text):
            return False, 0.0
        return False, 0.2 if has_wiki else 0.0

    def active_curiosity_hunt(
        self,
        trigger_text: str,
        surprise: float,
        agent=None,
        optimizer=None,
        sleep_eng=None,
    ) -> str:
        if surprise < 0.40:
            return ""
        candidates = [
            word
            for word in re.findall(r"[가-힣A-Za-z]{2,15}", trigger_text)
            if word not in self.visited
        ]
        if not candidates:
            return ""

        target = max(candidates, key=len)
        self.visited.add(target)
        wiki_text = self._fetch_wiki(target, "ko") or self._fetch_wiki(target, "en")
        social_text = self._fetch_reddit_search(target)
        primary = wiki_text or social_text
        is_verified, trust = self.verify_and_score(
            primary,
            social_text if wiki_text else "",
            bool(wiki_text),
        )

        combined = self._clean_text(f"{target}: {wiki_text} {social_text}")
        if len(combined) < 30:
            return ""

        # Keep discovery separate from training. This prototype has no
        # independent fact-checking pipeline; web text is untrusted input.
        new_terms = [
            term
            for term in re.findall(r"\\b[A-Z][a-z]{4,14}\\b|[가-힣]{3,8}", combined)
            if term not in self.visited
        ]
        for term in random.sample(new_terms, min(2, len(new_terms))):
            if len(self.curiosity_queue) < 60:
                self.curiosity_queue.insert(0, term)

        return (
            f"[Curiosity-Hunt: '{target}' 수집 완료; "
            f"자동 학습 보류(독립 사실 검증 미구현, evidence={trust:.2f})]"
        )

    def _imprint_knowledge(
        self,
        text: str,
        is_verified_fact: bool,
        trust: float,
        agent,
        optimizer,
        sleep_eng,
    ):
        """Explicitly disabled until a real source-verification pipeline exists."""
        raise RuntimeError(
            "Autonomous web imprinting is disabled: external text is untrusted "
            "and lexical overlap is not fact verification."
        )

    def digest_into_brain(self, agent, optimizer, sleep_consolidator) -> int:
        if not self.curiosity_queue:
            self.curiosity_queue = list(self.TECH_SEEDS)
        topic = self.curiosity_queue.pop(0)
        log = self.active_curiosity_hunt(
            topic,
            surprise=0.75,
            agent=agent,
            optimizer=optimizer,
            sleep_eng=sleep_consolidator,
        )
        return len(log)

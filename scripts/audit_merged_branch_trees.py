#!/usr/bin/env python3
"""Read-only audit: compare each merged PR branch HEAD tree with its merge commit tree."""
import csv
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

OWNER_REPO = os.environ["GITHUB_REPOSITORY"]
TOKEN = os.environ["GITHUB_TOKEN"]
API = "https://api.github.com"
KEEP = {
    "main", "master", "develop",
    "feature/hippocampal-cortical-consolidation",
    "feature/cortical-memory-attention",
    "feature/trainable-top-down-predictor-mainline",
    "research/allen-expanded-cell-discovery",
    "diagnose/workflow-dispatch-smoke-test",
}
EXCLUDED_PREFIXES = ("release/", "hotfix/", "dependabot/", "renovate/")
HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {TOKEN}",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "merged-branch-tree-audit",
}

def api_get(path):
    url = API + path
    for attempt in range(6):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code in (403, 429) and attempt < 5:
                retry = exc.headers.get("Retry-After")
                remaining = exc.headers.get("X-RateLimit-Remaining")
                reset = exc.headers.get("X-RateLimit-Reset")
                wait = int(retry) if retry else max(5, int(reset or 0) - int(time.time()) + 2) if remaining == "0" else 10 * (attempt + 1)
                print(f"API throttled; waiting {wait}s", flush=True)
                time.sleep(min(wait, 120))
                continue
            raise RuntimeError(f"GET {path} failed: HTTP {exc.code}: {body[:500]}") from exc
    raise RuntimeError(f"GET {path} exhausted retries")

def paged(path):
    result = []
    page = 1
    while True:
        separator = "&" if "?" in path else "?"
        batch = api_get(f"{path}{separator}per_page=100&page={page}")
        if not isinstance(batch, list):
            raise RuntimeError(f"Expected list from {path}")
        result.extend(batch)
        if len(batch) < 100:
            return result
        page += 1

def tree_sha(commit_sha):
    payload = api_get(f"/repos/{OWNER_REPO}/git/commits/{commit_sha}")
    return payload["tree"]["sha"]

def main():
    print(f"Repository: {OWNER_REPO}", flush=True)
    closed = paged(f"/repos/{OWNER_REPO}/pulls?state=closed")
    opened = paged(f"/repos/{OWNER_REPO}/pulls?state=open")
    branches = paged(f"/repos/{OWNER_REPO}/branches")
    open_names = {
        p.get("head", {}).get("ref")
        for p in opened
        if p.get("head", {}).get("repo", {}).get("full_name", "").lower() == OWNER_REPO.lower()
    }

    merged_pairs = {}
    for pr in closed:
        head = pr.get("head") or {}
        if (pr.get("merged_at")
            and head.get("repo", {}).get("full_name", "").lower() == OWNER_REPO.lower()
            and head.get("ref") and head.get("sha") and pr.get("merge_commit_sha")):
            key = (head["ref"], head["sha"])
            merged_pairs.setdefault(key, []).append(pr)

    candidates = []
    for branch in branches:
        name = branch["name"]
        sha = branch["commit"]["sha"]
        if name in KEEP or name in open_names or name.startswith(EXCLUDED_PREFIXES):
            continue
        prs = merged_pairs.get((name, sha), [])
        if prs:
            candidates.append((branch, prs))

    rows = []
    total = len(candidates)
    for index, (branch, prs) in enumerate(candidates, 1):
        name = branch["name"]
        head_sha = branch["commit"]["sha"]
        try:
            branch_tree = tree_sha(head_sha)
            merge_trees = []
            matched = []
            for pr in prs:
                merge_sha = pr["merge_commit_sha"]
                merge_tree = tree_sha(merge_sha)
                merge_trees.append(merge_tree)
                if branch_tree == merge_tree:
                    matched.append(pr)
            status = "TREE_MATCH" if matched else "TREE_DIFFERENT"
            chosen = matched[-1] if matched else prs[-1]
            rows.append({
                "branch": name,
                "branch_sha": head_sha,
                "branch_tree_sha": branch_tree,
                "pr_numbers": ";".join(str(p["number"]) for p in prs),
                "pr_titles": " | ".join(p.get("title", "") for p in prs),
                "merge_commit_shas": ";".join(p["merge_commit_sha"] for p in prs),
                "merge_tree_shas": ";".join(merge_trees),
                "matched_pr_numbers": ";".join(str(p["number"]) for p in matched),
                "status": status,
                "error": "",
            })
        except Exception as exc:
            rows.append({
                "branch": name,
                "branch_sha": head_sha,
                "branch_tree_sha": "",
                "pr_numbers": ";".join(str(p["number"]) for p in prs),
                "pr_titles": " | ".join(p.get("title", "") for p in prs),
                "merge_commit_shas": ";".join(p["merge_commit_sha"] for p in prs),
                "merge_tree_shas": "",
                "matched_pr_numbers": "",
                "status": "ERROR",
                "error": str(exc),
            })
        if index % 10 == 0 or index == total:
            print(f"Checked {index}/{total}", flush=True)

    os.makedirs("audit-results", exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = "audit-results/merged-branch-tree-audit.csv"
    json_path = "audit-results/merged-branch-tree-audit.json"
    fields = list(rows[0].keys()) if rows else [
        "branch", "branch_sha", "branch_tree_sha", "pr_numbers", "pr_titles",
        "merge_commit_shas", "merge_tree_shas", "matched_pr_numbers", "status", "error"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "repository": OWNER_REPO,
        "generated_at": timestamp,
        "candidate_count": total,
        "tree_match": sum(r["status"] == "TREE_MATCH" for r in rows),
        "tree_different": sum(r["status"] == "TREE_DIFFERENT" for r in rows),
        "errors": sum(r["status"] == "ERROR" for r in rows),
        "open_pr_branches_excluded": len(open_names),
        "protected_names_excluded": sorted(KEEP),
        "rows": rows,
        "note": "Read-only audit. No branches were deleted. TREE_MATCH means the branch HEAD tree is identical to at least one associated merged PR merge-commit tree. TREE_DIFFERENT requires review; it is not proof that the branch contains unmerged work."
    }
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("# Merged branch tree audit\n\n")
            stream.write(f"- Candidate branches: **{total}**\n")
            stream.write(f"- Exact tree matches: **{report['tree_match']}**\n")
            stream.write(f"- Tree differences (manual review): **{report['tree_different']}**\n")
            stream.write(f"- Errors: **{report['errors']}**\n\n")
            stream.write("This workflow is read-only. No branches were deleted.\n\n")
            stream.write("Full CSV and JSON reports are attached as workflow artifacts.\n")
    print(json.dumps({k: report[k] for k in ("candidate_count", "tree_match", "tree_different", "errors")}, indent=2), flush=True)

if __name__ == "__main__":
    main()

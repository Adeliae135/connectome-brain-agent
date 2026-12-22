#!/usr/bin/env python3
"""Read-only follow-up audit for TREE_DIFFERENT merged branches.

A PATCH_MATCH means every associated merged PR file patch is byte-for-byte
identical to its merge-commit file patch. It is evidence for the separate
safe-cleanup workflow, never standalone deletion authorization.
"""
import csv
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

REPO = os.environ["GITHUB_REPOSITORY"]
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
    "User-Agent": "merged-branch-patch-audit",
}

def get(path):
    for attempt in range(6):
        req = urllib.request.Request(API + path, headers=HEADERS)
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
                print(f"Rate limited; waiting {min(wait,120)}s", flush=True)
                time.sleep(min(wait, 120))
                continue
            raise RuntimeError(f"GET {path}: HTTP {exc.code}: {body[:400]}")
    raise RuntimeError(f"GET {path}: retries exhausted")

def pages(path):
    result, page = [], 1
    while True:
        sep = "&" if "?" in path else "?"
        batch = get(f"{path}{sep}per_page=100&page={page}")
        if not isinstance(batch, list):
            raise RuntimeError(f"Expected list: {path}")
        result.extend(batch)
        if len(batch) < 100:
            return result
        page += 1

def normalize_files(items):
    result = {}
    for item in items:
        name = item.get("filename")
        patch = item.get("patch")
        if not name or patch is None:
            return None
        result[name] = {
            "patch": patch,
            "status": item.get("status"),
            "additions": item.get("additions"),
            "deletions": item.get("deletions"),
        }
    return result

def main():
    print(f"Repository: {REPO}", flush=True)
    closed = pages(f"/repos/{REPO}/pulls?state=closed")
    opened = pages(f"/repos/{REPO}/pulls?state=open")
    branches = pages(f"/repos/{REPO}/branches")
    open_names = {
        p.get("head", {}).get("ref")
        for p in opened
        if (p.get("head") or {}).get("repo", {}).get("full_name", "").lower() == REPO.lower()
    }
    merged_by_ref = {}
    for pr in closed:
        head = pr.get("head") or {}
        if (pr.get("merged_at")
            and head.get("repo", {}).get("full_name", "").lower() == REPO.lower()
            and head.get("ref") and head.get("sha") and pr.get("merge_commit_sha")):
            merged_by_ref.setdefault((head["ref"], head["sha"]), []).append(pr)

    candidates = []
    for branch in branches:
        name, sha = branch["name"], branch["commit"]["sha"]
        if name in KEEP or name in open_names or name.startswith(EXCLUDED_PREFIXES):
            continue
        prs = merged_by_ref.get((name, sha), [])
        if prs:
            candidates.append((branch, prs))

    rows = []
    for idx, (branch, prs) in enumerate(candidates, 1):
        name, head_sha = branch["name"], branch["commit"]["sha"]
        # Only inspect entries that the first audit could not prove by tree equality.
        try:
            head_commit = get(f"/repos/{REPO}/git/commits/{head_sha}")
            head_tree = head_commit["tree"]["sha"]
            if all(head_tree == get(f"/repos/{REPO}/git/commits/{p['merge_commit_sha']}")["tree"]["sha"] for p in prs):
                continue
            statuses = []
            for pr in prs:
                number, merge_sha = pr["number"], pr["merge_commit_sha"]
                pr_files = pages(f"/repos/{REPO}/pulls/{number}/files")
                merge_commit = get(f"/repos/{REPO}/commits/{merge_sha}")
                pr_map = normalize_files(pr_files)
                merge_map = normalize_files(merge_commit.get("files") or [])
                if pr_map is None or merge_map is None:
                    status = "INCOMPLETE_PATCH"
                    detail = "At least one file patch is unavailable or truncated by the API."
                elif set(pr_map) != set(merge_map):
                    status = "PATCH_DIFFERENT"
                    detail = f"File set differs: PR={len(pr_map)}, merge commit={len(merge_map)}."
                elif all(pr_map[k]["patch"] == merge_map[k]["patch"] for k in pr_map):
                    status = "PATCH_MATCH"
                    detail = "All changed-file patches match byte-for-byte."
                else:
                    different = [k for k in pr_map if pr_map[k]["patch"] != merge_map[k]["patch"]]
                    status = "PATCH_DIFFERENT"
                    detail = "Patch differs in: " + "; ".join(different[:20])
                statuses.append({
                    "pr_number": number,
                    "merge_commit_sha": merge_sha,
                    "status": status,
                    "detail": detail,
                })
            if statuses and all(x["status"] == "PATCH_MATCH" for x in statuses):
                overall = "PATCH_MATCH"
            elif any(x["status"] == "INCOMPLETE_PATCH" for x in statuses):
                overall = "INCOMPLETE_PATCH"
            else:
                overall = "PATCH_DIFFERENT"
            rows.append({
                "branch": name,
                "branch_sha": head_sha,
                "pr_numbers": ";".join(str(p["number"]) for p in prs),
                "pr_titles": " | ".join(p.get("title", "") for p in prs),
                "status": overall,
                "pr_evidence": json.dumps(statuses, ensure_ascii=False),
                "review_required": overall != "PATCH_MATCH",
                "deletion_authorized": False,
            })
        except Exception as exc:
            rows.append({
                "branch": name, "branch_sha": head_sha,
                "pr_numbers": ";".join(str(p["number"]) for p in prs),
                "pr_titles": " | ".join(p.get("title", "") for p in prs),
                "status": "ERROR", "pr_evidence": str(exc),
                "review_required": True, "deletion_authorized": False,
            })
        if idx % 5 == 0 or idx == len(candidates):
            print(f"Processed {idx}/{len(candidates)} candidate branches", flush=True)

    os.makedirs("patch-audit-results", exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = "patch-audit-results/merged-branch-patch-audit.csv"
    json_path = "patch-audit-results/merged-branch-patch-audit.json"
    fields = ["branch", "branch_sha", "pr_numbers", "pr_titles", "status", "pr_evidence", "review_required", "deletion_authorized"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {key: sum(r["status"] == key for r in rows) for key in ("PATCH_MATCH", "PATCH_DIFFERENT", "INCOMPLETE_PATCH", "ERROR")}
    report = {
        "repository": REPO, "generated_at": stamp,
        "candidate_count": len(rows), "counts": counts, "rows": rows,
        "policy": "Read-only. PATCH_MATCH requires every associated merged PR patch to match byte-for-byte. It is evidence only; safe cleanup must separately recheck branch HEAD, open PRs, protection, and merge ancestry. This audit never deletes branches."
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("# Merged branch patch audit\n\n")
            f.write(f"- Non-tree-matching candidates reviewed: **{len(rows)}**\n")
            for key, value in counts.items():
                f.write(f"- {key}: **{value}**\n")
            f.write("\nThis audit is read-only. No branch deletion is authorized.\n")
    print(json.dumps({"candidate_count": len(rows), "counts": counts}, indent=2), flush=True)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Delete branches only when every associated merged PR patch is identical.

PATCH_MATCH is evidence, not standalone authorization. Before deletion this
script rechecks every PR, exact branch HEAD, open-PR exclusion, protection,
and merge-commit ancestry.
"""
import csv
import json
import os
import time
import urllib.error
import urllib.request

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
    "User-Agent": "safe-patch-matched-branch-cleanup",
}


def request(path, method="GET"):
    for attempt in range(6):
        req = urllib.request.Request(API + path, headers=HEADERS, method=method)
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                body = response.read()
                return json.loads(body.decode("utf-8")) if body else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if method == "DELETE" and exc.code == 404:
                return {"not_found": True}
            if exc.code in (403, 429) and attempt < 5:
                retry = exc.headers.get("Retry-After")
                remaining = exc.headers.get("X-RateLimit-Remaining")
                reset = exc.headers.get("X-RateLimit-Reset")
                wait = int(retry) if retry else max(5, int(reset or 0) - int(time.time()) + 2) if remaining == "0" else 10 * (attempt + 1)
                wait = min(wait, 120)
                print(f"Rate limited; waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {body[:400]}")
    raise RuntimeError(f"{method} {path}: retries exhausted")


def pages(path):
    result = []
    page = 1
    while True:
        separator = "&" if "?" in path else "?"
        batch = request(f"{path}{separator}per_page=100&page={page}")
        if not isinstance(batch, list):
            raise RuntimeError(f"Expected a list from {path}")
        result.extend(batch)
        if len(batch) < 100:
            return result
        page += 1


def branch_map():
    return {item["name"]: item for item in pages(f"/repos/{REPO}/branches")}


def open_pr_branches():
    return {
        pr["head"]["ref"]
        for pr in pages(f"/repos/{REPO}/pulls?state=open")
        if pr.get("head", {}).get("repo", {}).get("full_name", "").lower() == REPO.lower()
    }


def main_is_descendant(merge_sha):
    comparison = request(f"/repos/{REPO}/compare/{merge_sha}...main")
    return comparison.get("status") in ("ahead", "identical") and comparison.get("behind_by") == 0


def verify_pr_evidence(branch, branch_sha, evidence):
    if not evidence or any(item.get("status") != "PATCH_MATCH" for item in evidence):
        return False, "not every associated PR patch matches"
    for item in evidence:
        number = item.get("pr_number")
        merge_sha = item.get("merge_commit_sha")
        if not number or not merge_sha:
            return False, "missing PR or merge-commit evidence"
        pr = request(f"/repos/{REPO}/pulls/{number}")
        head = pr.get("head") or {}
        if not pr.get("merged_at"):
            return False, f"PR #{number} is not merged"
        if pr.get("merge_commit_sha") != merge_sha:
            return False, f"PR #{number} merge SHA changed"
        if head.get("ref") != branch or head.get("sha") != branch_sha:
            return False, f"PR #{number} no longer identifies the audited branch HEAD"
        if (head.get("repo") or {}).get("full_name", "").lower() != REPO.lower():
            return False, f"PR #{number} is not from this repository"
        if not main_is_descendant(merge_sha):
            return False, f"PR #{number} merge commit is not reachable from main"
    return True, ""


def main():
    report_path = "patch-audit-results/merged-branch-patch-audit.csv"
    if not os.path.exists(report_path):
        raise RuntimeError(f"Patch audit report is missing: {report_path}")
    with open(report_path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    deleted, skipped, failed = [], [], []
    initial_branches = branch_map()
    initial_open = open_pr_branches()

    for row in rows:
        branch = row["branch"]
        branch_sha = row["branch_sha"]
        if row["status"] != "PATCH_MATCH":
            continue
        if branch in KEEP or branch.startswith(EXCLUDED_PREFIXES):
            skipped.append({"branch": branch, "reason": "protected by cleanup policy"})
            continue
        if branch in initial_open:
            skipped.append({"branch": branch, "reason": "used by an open PR"})
            continue

        evidence = json.loads(row["pr_evidence"])
        valid, reason = verify_pr_evidence(branch, branch_sha, evidence)
        if not valid:
            skipped.append({"branch": branch, "reason": reason})
            continue
        current = initial_branches.get(branch)
        if not current or current["commit"]["sha"] != branch_sha or current.get("protected", False):
            skipped.append({"branch": branch, "reason": "branch missing, protected, or HEAD changed"})
            continue

        # Revalidate immutable PR evidence first, then perform the live branch
        # and open-PR checks immediately before deleting the ref.
        valid, reason = verify_pr_evidence(branch, branch_sha, evidence)
        if not valid:
            skipped.append({"branch": branch, "reason": "final evidence recheck: " + reason})
            continue
        if branch in open_pr_branches():
            skipped.append({"branch": branch, "reason": "a new open PR now uses this branch"})
            continue
        latest = branch_map().get(branch)
        if not latest or latest["commit"]["sha"] != branch_sha or latest.get("protected", False):
            skipped.append({"branch": branch, "reason": "branch changed or became protected during final recheck"})
            continue

        try:
            result = request(f"/repos/{REPO}/git/refs/heads/{branch}", method="DELETE")
            if result.get("not_found"):
                skipped.append({"branch": branch, "reason": "branch was already deleted"})
            else:
                deleted.append(branch)
                print(f"DELETED_PATCH_MATCH: {branch}", flush=True)
        except Exception as exc:
            failed.append({"branch": branch, "reason": str(exc)})
            print(f"FAILED_PATCH_MATCH: {branch}: {exc}", flush=True)

    # A branch whose exact tip commit is already an ancestor of main has no
    # unique commits left. This catches branches merged indirectly or without a PR.
    ancestor_deleted = []
    for branch, item in branch_map().items():
        branch_sha = item["commit"]["sha"]
        if branch in KEEP or branch.startswith(EXCLUDED_PREFIXES):
            continue
        if item.get("protected", False):
            continue
        try:
            if not main_is_descendant(branch_sha):
                continue
            if branch in open_pr_branches():
                skipped.append({"branch": branch, "reason": "used by an open PR during ancestry sweep"})
                continue
            latest = branch_map().get(branch)
            if not latest or latest["commit"]["sha"] != branch_sha or latest.get("protected", False):
                skipped.append({"branch": branch, "reason": "branch changed or became protected during ancestry sweep"})
                continue
            if not main_is_descendant(branch_sha):
                skipped.append({"branch": branch, "reason": "branch tip is no longer reachable from main"})
                continue
            result = request(f"/repos/{REPO}/git/refs/heads/{branch}", method="DELETE")
            if result.get("not_found"):
                skipped.append({"branch": branch, "reason": "branch was already deleted during ancestry sweep"})
            else:
                ancestor_deleted.append(branch)
                print(f"DELETED_MAIN_ANCESTOR: {branch}", flush=True)
        except Exception as exc:
            failed.append({"branch": branch, "reason": "ancestry sweep: " + str(exc)})
            print(f"FAILED_MAIN_ANCESTOR: {branch}: {exc}", flush=True)

    summary = {
        "repository": REPO,
        "patch_match_rows": sum(row["status"] == "PATCH_MATCH" for row in rows),
        "ancestor_deleted": ancestor_deleted,
        "ancestor_deleted_count": len(ancestor_deleted),
        "deleted": deleted,
        "deleted_count": len(deleted),
        "ancestor_deleted_count": len(ancestor_deleted),
        "skipped": skipped,
        "skipped_count": len(skipped),
        "failed": failed,
        "failed_count": len(failed),
        "policy": "Delete only when every associated merged PR patch matches, exact branch HEAD is unchanged, no open PR uses it, the branch is unprotected, and every merge commit remains reachable from main."
    }
    os.makedirs("patch-cleanup-results", exist_ok=True)
    with open("patch-cleanup-results/patch-branch-cleanup.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as stream:
            stream.write("### Patch-evidence branch cleanup\n\n")
            stream.write(f"- Patch-matched branches deleted: **{len(deleted)}**\n")
            stream.write(f"- Main-ancestor branches deleted: **{len(ancestor_deleted)}**\n")
            stream.write(f"- Skipped after recheck: **{len(skipped)}**\n")
            stream.write(f"- Failed: **{len(failed)}**\n")
            if skipped:
                stream.write("\nRetained branches:\n")
                for item in skipped:
                    stream.write(f"- {item['branch']} — {item['reason']}\n")
            if failed:
                stream.write("\nDeletion errors:\n")
                for item in failed:
                    stream.write(f"- {item['branch']} — {item['reason']}\n")
    print(json.dumps({
        "patch_match_rows": summary["patch_match_rows"],
        "deleted_count": len(deleted),
        "ancestor_deleted_count": len(ancestor_deleted),
        "skipped_count": len(skipped),
        "failed_count": len(failed),
    }, indent=2), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Delete only branches whose complete changed-path tree entries equal main.

Every candidate is rechecked against live GitHub refs, protection, and open PRs
immediately before deletion. No semantic similarity is used as evidence.
"""
import json, os, subprocess, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO=os.environ.get("GITHUB_REPOSITORY","Adeliae135/connectome-brain-agent")
TOKEN=os.environ.get("GITHUB_TOKEN","")
API="https://api.github.com"
REPORT=Path("branch-audit-results/branch-inventory.json")
OUT=Path("branch-audit-results/content-identical-cleanup.json")


def git(*args, check=True):
    p=subprocess.run(["git",*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if check and p.returncode: raise RuntimeError(p.stderr)
    return p.stdout.strip()


def api(path, method="GET"):
    headers={"Accept":"application/vnd.github+json",
             "X-GitHub-Api-Version":"2022-11-28"}
    if TOKEN: headers["Authorization"]="Bearer "+TOKEN
    req=urllib.request.Request(API+path,headers=headers,method=method)
    with urllib.request.urlopen(req,timeout=30) as response:
        if response.status == 204: return None
        raw=response.read()
        return json.loads(raw) if raw else None


def branch_map():
    return {x["name"]:x for x in api(f"/repos/{REPO}/branches?per_page=100")}


def open_pr_branches():
    prs=api(f"/repos/{REPO}/pulls?state=open&per_page=100")
    return {p["head"]["ref"] for p in prs
            if p.get("head",{}).get("repo",{}).get("full_name")==REPO}


def tree_entry(ref,path):
    raw=git("ls-tree",ref,"--",path,check=False)
    if not raw: return None
    meta,actual=raw.split("\t",1)
    mode,kind,sha=meta.split()
    return {"mode":mode,"type":kind,"sha":sha}


def content_matches_main(branch):
    ref="origin/"+branch
    for line in git("diff","--name-status","-M",f"origin/main...{ref}").splitlines():
        parts=line.split("\t")
        status=parts[0]
        if status.startswith(("R","C")):
            return False, "rename_or_copy_requires_manual_review"
        path=parts[-1]
        if tree_entry("origin/main",path) != tree_entry(ref,path):
            return False, "changed_path_tree_entry_differs"
    return True, "all_changed_path_tree_entries_match_main"



def cleanup_verified_superseded(report, main_sha):
    """Delete only exact-head branches explicitly reviewed in the repository manifest."""
    manifest_path=Path("docs/branch-audit/verified-superseded-branches.json")
    if not manifest_path.exists():
        return {"candidate_count":0,"deleted_count":0,"skipped_count":0,
                "failed_count":0,"results":[]}
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    report_by_name={item["name"]:item for item in report["branches"]}
    git("fetch","--prune","origin","+refs/heads/*:refs/remotes/origin/*")
    live_branches=branch_map()
    open_branches=open_pr_branches()
    results=[]
    deleted=skipped=failed=0

    for item in manifest.get("branches",[]):
        name=item.get("name","")
        reason=item.get("reason","").strip()
        expected=item.get("expected_head_sha","")
        snapshot=report_by_name.get(name)
        if not name or not reason or not expected or snapshot is None:
            results.append({"branch":name,"result":"skipped","reason":"missing_review_or_audit_entry"})
            skipped+=1; continue
        if snapshot["sha"] != expected:
            results.append({"branch":name,"result":"skipped","reason":"manifest_head_sha_mismatch"})
            skipped+=1; continue
        if snapshot.get("protected",True) or snapshot.get("classification")=="OPEN_PR_PRESERVE":
            results.append({"branch":name,"result":"skipped","reason":"protected_or_open_pr_in_audit"})
            skipped+=1; continue

        allowed_branch_only=set(item.get("allowed_branch_only_paths",[]))
        allowed_main_only=set(item.get("allowed_main_only_paths",[]))
        branch_only={x["path"] for x in snapshot["changed_files"]
                     if x.get("main_blob") is None and x.get("branch_blob") is not None}
        main_only={x["path"] for x in snapshot["changed_files"]
                   if x.get("main_blob") is not None and x.get("branch_blob") is None}
        renames=[x["path"] for x in snapshot["changed_files"]
                 if str(x.get("status","")).startswith(("R","C"))]
        if not branch_only.issubset(allowed_branch_only):
            results.append({"branch":name,"result":"skipped","reason":"unreviewed_branch_only_paths",
                            "paths":sorted(branch_only-allowed_branch_only)})
            skipped+=1; continue
        if not main_only.issubset(allowed_main_only):
            results.append({"branch":name,"result":"skipped","reason":"unreviewed_branch_deletions",
                            "paths":sorted(main_only-allowed_main_only)})
            skipped+=1; continue
        if renames:
            results.append({"branch":name,"result":"skipped","reason":"rename_or_copy_requires_manual_path_review",
                            "paths":renames})
            skipped+=1; continue

        live=live_branches.get(name)
        if live is None:
            results.append({"branch":name,"result":"skipped","reason":"branch_missing"})
            skipped+=1; continue
        if live.get("protected",True):
            results.append({"branch":name,"result":"skipped","reason":"branch_protected"})
            skipped+=1; continue
        if name in open_branches or snapshot.get("open_prs"):
            results.append({"branch":name,"result":"skipped","reason":"open_pr_uses_branch"})
            skipped+=1; continue
        if live["commit"]["sha"] != expected or git("rev-parse","origin/"+name) != expected:
            results.append({"branch":name,"result":"skipped","reason":"branch_head_changed"})
            skipped+=1; continue

        # Final live recheck immediately before deletion.
        current_main=api(f"/repos/{REPO}/commits/main")["sha"]
        current_branches=branch_map()
        current_open=open_pr_branches()
        current=current_branches.get(name)
        if current_main != main_sha:
            results.append({"branch":name,"result":"skipped","reason":"main_moved_during_cleanup"})
            skipped+=1; continue
        if current is None or current.get("protected",True) or current["commit"]["sha"] != expected:
            results.append({"branch":name,"result":"skipped","reason":"branch_changed_or_protected_at_final_check"})
            skipped+=1; continue
        if name in current_open:
            results.append({"branch":name,"result":"skipped","reason":"open_pr_added_at_final_check"})
            skipped+=1; continue

        encoded=urllib.parse.quote(name,safe="/")
        try:
            api(f"/repos/{REPO}/git/refs/heads/{encoded}",method="DELETE")
            results.append({"branch":name,"result":"deleted","sha":expected,
                            "reason":reason,"allowed_branch_only_paths":sorted(branch_only)})
            deleted+=1
        except Exception as exc:
            results.append({"branch":name,"result":"failed","reason":str(exc)})
            failed+=1

    return {"candidate_count":len(manifest.get("branches",[])),
            "deleted_count":deleted,"skipped_count":skipped,
            "failed_count":failed,"results":results}

def main():
    report=json.loads(REPORT.read_text(encoding="utf-8"))
    git("fetch","--prune","origin","+refs/heads/*:refs/remotes/origin/*")
    main_sha=git("rev-parse","origin/main")
    if main_sha != report["main_sha"]:
        raise RuntimeError("main moved after audit; refusing stale cleanup")

    live_branches=branch_map()
    open_branches=open_pr_branches()
    candidates=[b for b in report["branches"]
                if b["classification"]=="CONTENT_IDENTICAL_CLEANUP_CANDIDATE"]
    results=[]
    deleted=skipped=failed=0

    for item in candidates:
        name=item["name"]
        snapshot_sha=item["sha"]
        live=live_branches.get(name)
        if live is None:
            results.append({"branch":name,"result":"skipped","reason":"branch_missing"})
            skipped+=1; continue
        if live.get("protected",True):
            results.append({"branch":name,"result":"skipped","reason":"branch_protected"})
            skipped+=1; continue
        if name in open_branches:
            results.append({"branch":name,"result":"skipped","reason":"open_pr_uses_branch"})
            skipped+=1; continue
        if live["commit"]["sha"] != snapshot_sha:
            results.append({"branch":name,"result":"skipped","reason":"branch_head_changed"})
            skipped+=1; continue
        if git("rev-parse","origin/"+name) != snapshot_sha:
            results.append({"branch":name,"result":"skipped","reason":"fetched_head_mismatch"})
            skipped+=1; continue
        matches,reason=content_matches_main(name)
        if not matches:
            results.append({"branch":name,"result":"skipped","reason":reason})
            skipped+=1; continue

        # Final live recheck immediately before the destructive API call.
        current_main=api(f"/repos/{REPO}/commits/main")["sha"]
        current_branches=branch_map()
        current_open=open_pr_branches()
        current=current_branches.get(name)
        if current_main != main_sha:
            results.append({"branch":name,"result":"skipped","reason":"main_moved_during_cleanup"})
            skipped+=1; continue
        if current is None or current.get("protected",True) or current["commit"]["sha"] != snapshot_sha:
            results.append({"branch":name,"result":"skipped","reason":"branch_changed_or_protected_at_final_check"})
            skipped+=1; continue
        if name in current_open:
            results.append({"branch":name,"result":"skipped","reason":"open_pr_added_at_final_check"})
            skipped+=1; continue
        matches,reason=content_matches_main(name)
        if not matches:
            results.append({"branch":name,"result":"skipped","reason":"final_"+reason})
            skipped+=1; continue

        encoded=urllib.parse.quote(name,safe="/")
        try:
            api(f"/repos/{REPO}/git/refs/heads/{encoded}",method="DELETE")
            results.append({"branch":name,"result":"deleted","sha":snapshot_sha,
                            "reason":"all_changed_path_tree_entries_match_main"})
            deleted+=1
        except Exception as exc:
            results.append({"branch":name,"result":"failed","reason":str(exc)})
            failed+=1

    manual=cleanup_verified_superseded(report,main_sha)
    output={"generated_at":datetime.now(timezone.utc).isoformat(),
            "repository":REPO,"main_sha":main_sha,
            "candidate_count":len(candidates),"deleted_count":deleted,
            "skipped_count":skipped,"failed_count":failed,"results":results,
            "manual_superseded":manual,
            "safety":{"automatic_phase_only_deletes_content_identical_candidates":True,
                      "manual_phase_requires_exact_head_allowlist_and_reason":True,
                      "manual_branch_only_paths_must_be_explicitly_allowlisted":True,
                      "open_prs_preserved":True,"protected_branches_preserved":True,
                      "head_and_main_rechecked_before_delete":True,
                      "rename_copy_changes_never_auto_deleted":True}}
    OUT.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"content_identical":{k:output[k] for k in
          ("candidate_count","deleted_count","skipped_count","failed_count")},
          "manual_superseded":manual,"main_sha":main_sha},ensure_ascii=False))
    if failed or manual["failed_count"]: raise SystemExit(1)


if __name__=="__main__": main()

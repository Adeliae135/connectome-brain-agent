#!/usr/bin/env python3
"""Read-only full inventory of remote branches. Never modifies or deletes refs."""
import ast, hashlib, json, os, subprocess, urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO=os.environ.get("GITHUB_REPOSITORY","Adeliae135/connectome-brain-agent")
TOKEN=os.environ.get("GITHUB_TOKEN","")
OUT=Path("branch-audit-results"); OUT.mkdir(exist_ok=True)

def git(*args, check=True):
    p=subprocess.run(["git",*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if check and p.returncode: raise RuntimeError(p.stderr)
    return p.stdout.strip()

def api(url):
    h={"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}
    if TOKEN: h["Authorization"]="Bearer "+TOKEN
    req=urllib.request.Request(url,headers=h)
    with urllib.request.urlopen(req,timeout=30) as r: return json.load(r)

def all_prs():
    out=[]; page=1
    while True:
        batch=api(f"https://api.github.com/repos/{REPO}/pulls?state=all&per_page=100&page={page}")
        out.extend(batch)
        if len(batch)<100: return out
        page+=1

def remote_branches():
    rows=git("for-each-ref","--format=%(refname:strip=3)%09%(objectname)","refs/remotes/origin").splitlines()
    return sorted(tuple(x.split("\t",1)) for x in rows if x and x.split("\t",1)[0] not in ("HEAD","main"))

def tree_entry(ref, path):
    raw=git("ls-tree",ref,"--",path,check=False)
    if not raw: return None
    meta,actual=raw.split("\\t",1)
    mode,kind,sha=meta.split()
    return {"mode":mode,"type":kind,"sha":sha}

def symbols(ref, paths):
    out={}
    for path in paths:
        if not path.endswith(".py"): continue
        p=subprocess.run(["git","show",f"{ref}:{path}"],text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        if p.returncode: continue
        try: tree=ast.parse(p.stdout)
        except SyntaxError: continue
        names=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
        if names: out[path]=names
    return out

def main_references(symbol_map):
    corpus=[]
    for path in git("ls-files","*.py").splitlines():
        try: corpus.append((path,Path(path).read_text(encoding="utf-8")))
        except (OSError,UnicodeError): pass
    result={}
    for source,names in symbol_map.items():
        hits={name:[p for p,text in corpus if p!=source and name in text][:25] for name in names}
        hits={k:v for k,v in hits.items() if v}
        if hits: result[source]=hits
    return result

def main():
    git("fetch","--prune","origin","+refs/heads/*:refs/remotes/origin/*")
    main_sha=git("rev-parse","origin/main")
    main_tree=git("rev-parse","origin/main^{tree}")
    branch_meta={x["name"]:x for x in api(f"https://api.github.com/repos/{REPO}/branches?per_page=100")}
    prs=defaultdict(list)
    for p in all_prs():
        h=p.get("head") or {}
        if (h.get("repo") or {}).get("full_name")==REPO:
            prs[h.get("ref")].append({"number":p["number"],"state":p["state"],
              "merged":bool(p.get("merged_at")),"title":p["title"],
              "head_sha":h.get("sha"),"merge_sha":p.get("merge_commit_sha"),
              "url":p.get("html_url")})
    branches=[]
    for name,sha in remote_branches():
        ref="origin/"+name
        tree=git("rev-parse",f"{ref}^{{tree}}")
        merge_base=git("merge-base","origin/main",ref,check=False) or None
        ahead=int(git("rev-list","--count",f"origin/main..{ref}"))
        behind=int(git("rev-list","--count",f"{ref}..origin/main"))
        ancestor=subprocess.run(["git","merge-base","--is-ancestor",ref,"origin/main"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
        changes=[]
        for line in git("diff","--name-status","-M",f"origin/main...{ref}").splitlines():
            parts=line.split("\\t"); status=parts[0]; path=parts[-1]
            main_entry=tree_entry("origin/main",path)
            branch_entry=tree_entry(ref,path)
            # Renames/copies need a two-path proof; conservatively preserve them.
            equal=(main_entry==branch_entry) and not status.startswith(("R","C"))
            changes.append({"status":status,"path":path,"main_entry":main_entry,
              "branch_entry":branch_entry,"main_blob":None if main_entry is None else main_entry["sha"],
              "branch_blob":None if branch_entry is None else branch_entry["sha"],
              "blob_equal":equal,"tree_entry_equal":equal})
        commits=[]
        for row in git("log","--format=%H%x09%ad%x09%s","--date=iso-strict",f"origin/main..{ref}").splitlines()[:300]:
            p=row.split("\t",2)
            if len(p)==3: commits.append({"sha":p[0],"date":p[1],"subject":p[2]})
        diff=subprocess.run(["git","diff","--binary",f"origin/main...{ref}"],stdout=subprocess.PIPE,check=True).stdout
        diff_hash=hashlib.sha256(diff).hexdigest()
        symbol_map=symbols(ref,[x["path"] for x in changes])
        linked=prs.get(name,[]); opened=[p for p in linked if p["state"]=="open"]
        content_identical=all(x["tree_entry_equal"] for x in changes)
        protected=bool(branch_meta.get(name,{}).get("protected",True))
        if opened: classification="OPEN_PR_PRESERVE"
        elif protected: classification="PROTECTED_PRESERVE"
        elif tree==main_tree: classification="EXACT_TREE_MATCH_CLEANUP_CANDIDATE"
        elif ancestor: classification="TIP_ANCESTOR_OF_MAIN_CLEANUP_CANDIDATE"
        elif content_identical: classification="CONTENT_IDENTICAL_CLEANUP_CANDIDATE"
        elif ahead==0: classification="NO_UNIQUE_COMMITS_REVIEW"
        else: classification="UNIQUE_OR_PARTIAL_WORK_REVIEW_REQUIRED"
        branches.append({"name":name,"sha":sha,"tree_sha":tree,"main_sha":main_sha,
          "protected":protected,"content_identical":content_identical,
          "merge_base":merge_base,"ahead_commits":ahead,"behind_commits":behind,
          "tip_is_ancestor_of_main":ancestor,"exact_tree_match":tree==main_tree,
          "classification":classification,"linked_prs":linked,"open_prs":opened,
          "changed_file_count":len(changes),"changed_files":changes,
          "diff_sha256":diff_hash,"commits":commits,"branch_symbols":symbol_map,
          "main_symbol_reference_evidence":main_references(symbol_map),
          "commit_list_truncated":len(commits)>=300})
    clusters=[]
    for i,a in enumerate(branches):
        aset={x["path"] for x in a["changed_files"]}
        for b in branches[i+1:]:
            bset={x["path"] for x in b["changed_files"]}
            if not aset or not bset: continue
            score=len(aset&bset)/len(aset|bset)
            same=a["diff_sha256"]==b["diff_sha256"]
            if score>=0.65 or same:
                clusters.append({"branches":[a["name"],b["name"]],
                  "shared_files":sorted(aset&bset),"jaccard":round(score,4),
                  "identical_diff":same,"review_only":True})
    counts={}
    for b in branches: counts[b["classification"]]=counts.get(b["classification"],0)+1
    report={"generated_at":datetime.now(timezone.utc).isoformat(),"repository":REPO,
      "main_sha":main_sha,"main_tree_sha":main_tree,"branch_count_excluding_main":len(branches),
      "classification_counts":counts,"branches":branches,"similarity_clusters":clusters,
      "safety":{"read_only":True,"automatic_deletion_performed":False,
        "similarity_is_not_deletion_evidence":True,"diverged_branches_require_content_review":True}}
    (OUT/"branch-inventory.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"branches":len(branches),"counts":counts,
      "similarity_clusters":len(clusters),"main_sha":main_sha}))

if __name__=="__main__": main()

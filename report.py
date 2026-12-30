"""Summarize held-out predictions with a group overlap check."""
import csv
import json
import argparse
from html import escape
from pathlib import Path
from collections import Counter


def evaluate(rows):
    groups, images, test = {}, set(), []
    split = Counter()
    for row in rows:
        uid, group, part, true, pred = [row[k].strip() for k in
            ["image","group","split","true","pred"]]
        if (not all([uid, group, true]) or uid in images or
                part not in {"train", "val", "test"}):
            raise ValueError("missing field, duplicate image or invalid split")
        images.add(uid)
        if groups.setdefault(group, part) != part:
            raise ValueError("one group appears in multiple splits")
        split[part] += 1
        if part == "test":
            if not pred:
                raise ValueError("missing test prediction")
            test.append((true,pred))
    if not test or not split["train"]:
        raise ValueError("train and test sets required")
    names = sorted({s for pair in test for s in pair})
    counts = Counter(test)
    matrix = [[counts[a,b] for b in names] for a in names]
    scores = {}
    for i, label in enumerate(names):
        tp = matrix[i][i]
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        scores[label] = dict(support=actual, precision=tp/max(1,predicted),
                             recall=tp/max(1,actual), f1=2*tp/(actual+predicted))
    return dict(split=split, accuracy=sum(a==b for a,b in test)/len(test),
                labels=names, rows_actual_columns_predicted=matrix, per_class=scores)


def draw(data, example):
    labels = data["labels"]
    matrix = data["rows_actual_columns_predicted"]
    dx = max(115, 11*max(map(len,labels))+20)
    w,h = max(540,dx*(len(labels)+1)+40), 145+62*len(labels)
    title = "Synthetic example" if example else "Test predictions"
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#0d1830" rx="16"/>',
         '<g font-family="sans-serif" fill="#ebf1ff" text-anchor="middle">',
         f'<text x="{w/2}" y="34" font-size="22">{title} · confusion matrix</text>',
         f'<text x="{w/2}" y="62" fill="#9ad8fb">Actual rows / predicted columns</text>']
    start = (w-dx*(len(labels)+1))/2
    for i,name in enumerate(labels):
        y = 107+62*i
        x = start+dx*(1+i)
        s.append(f'<text x="{x+dx/2}" y="94">{escape(name)}</text>')
        s.append(f'<text x="{start+dx/2}" y="{y+34}">{escape(name)}</text>')
        for j,n in enumerate(matrix[i]):
            x = start+dx*(1+j)
            color = "#166858" if i==j else "#873e5c" if n else "#20314d"
            s.append(f'<rect x="{x}" y="{y}" width="{dx-5}" height="56" fill="{color}" rx="6"/>')
            s.append(f'<text x="{x+dx/2}" y="{y+35}" font-size="21">{n}</text>')
    return "\n".join(s+["</g></svg>"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--example", action="store_true")
    args = p.parse_args()
    with args.csv.open(encoding="utf8") as stream:
        data = evaluate(csv.DictReader(stream))
    data["synthetic"] = args.example
    args.csv.with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n")
    args.csv.with_suffix(".svg").write_text(draw(data,args.example))

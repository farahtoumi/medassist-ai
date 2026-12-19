"""
Outils en ligne de commande pour le Module 3 (annotation).

  python scripts/annotation_tools.py preannotate
      -> data/annotation/preannotated_doccano.jsonl     (import dans Doccano : « Sequence labeling »)
      -> data/annotation/preannotated_labelstudio.json  (import dans Label Studio, avec label_studio_config.xml)

  python scripts/annotation_tools.py to-bio <export.jsonl|export.json> [--format doccano|labelstudio]
      -> <export>.bio.conll et <export>.bio.jsonl

  python scripts/annotation_tools.py agreement <annotateur_A.jsonl> <annotateur_B.jsonl>
      -> kappa de Cohen + précision / rappel / F1 par étiquette
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.annotation import core  # noqa: E402

ANN = ROOT / "data" / "annotation"


def load_any(path: Path, fmt: str | None) -> list[dict]:
    if path.suffix == ".json" or fmt == "labelstudio":
        return core.from_label_studio(json.loads(path.read_text(encoding="utf-8")))
    return [core.normalize_doccano(r) for r in core.read_jsonl(path)]


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preannotate")
    b = sub.add_parser("to-bio")
    b.add_argument("file", type=Path)
    b.add_argument("--format", choices=["doccano", "labelstudio"])
    a = sub.add_parser("agreement")
    a.add_argument("a", type=Path)
    a.add_argument("b", type=Path)
    args = p.parse_args()

    if args.cmd == "preannotate":
        records = core.preannotate_records(core.read_jsonl(ANN / "raw_texts.jsonl"))
        core.write_jsonl(ANN / "preannotated_doccano.jsonl", records)
        (ANN / "preannotated_labelstudio.json").write_text(
            json.dumps(core.to_label_studio(records), ensure_ascii=False, indent=1), encoding="utf-8")
        s = core.stats(records)
        print(f"{s['n_texts']} textes, {s['n_entities']} entités pré-annotées : {s['by_label']}")
        print("Fichiers : preannotated_doccano.jsonl, preannotated_labelstudio.json (dans data/annotation/)")
    elif args.cmd == "to-bio":
        records = load_any(args.file, args.format)
        bio = [core.to_bio(r) for r in records]
        stem = args.file.with_suffix("")
        Path(f"{stem}.bio.conll").write_text(core.to_conll(bio), encoding="utf-8")
        core.write_jsonl(f"{stem}.bio.jsonl", bio)
        print(f"{len(bio)} phrases converties -> {stem}.bio.conll / {stem}.bio.jsonl")
    else:
        res = core.agreement(load_any(args.a, None), load_any(args.b, None))
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

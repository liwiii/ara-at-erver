"""Compare full-vocabulary logits and greedy token sequences against the ONNX VLM."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from vision_eval_common import MODEL


def moments(ref, candidate):
    a = ref.astype(np.float64)
    b = candidate.astype(np.float64)
    delta = b - a
    return np.array(
        [
            a.size,
            np.abs(delta).sum(),
            delta @ delta,
            a @ a,
            b @ b,
            a @ b,
            np.abs(delta).max(),
        ]
    )


def measures(s):
    n, abs_sum, sq, a2, b2, dot, maximum = s
    return dict(
        mae=float(abs_sum / n),
        rmse=float(np.sqrt(sq / n)),
        max_abs=float(maximum),
        rel_l2=float(np.sqrt(sq / a2)),
        cosine=float(dot / np.sqrt(a2 * b2)),
    )


def top_five(a):
    return np.argpartition(a, -5)[-5:]


def score(a, b):
    sums = moments(a, b)
    ta, tb = int(a.argmax()), int(b.argmax())
    return sums, dict(
        **measures(sums),
        onnx_top1=ta,
        caffe_top1=tb,
        top1_equal=ta == tb,
        top5_overlap=int(np.intersect1d(top_five(a), top_five(b)).size),
    )


def aggregate(records):
    values = np.stack([s for s, _ in records])
    total = values.sum(axis=0)
    total[-1] = values[:, -1].max()
    return dict(
        **measures(total),
        vectors=len(records),
        top1_equal=sum(row["top1_equal"] for _, row in records),
        mean_top5_overlap=float(np.mean([row["top5_overlap"] for _, row in records])),
    )


def token_details(tok, ids, eos):
    seq = [int(t) for t in ids]
    stop = next((i + 1 for i, t in enumerate(seq) if t in eos), None)
    return dict(
        ids=seq,
        text=tok.decode(seq, skip_special_tokens=False),
        first_eos_position=stop,
        text_before_eos=tok.decode(seq[:stop], skip_special_tokens=True),
    )


def report(run, host_control):
    rows = json.loads((run / "prompts.json").read_text())
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    eos = json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"]
    eos = {eos} if isinstance(eos, int) else set(eos)
    target = run / ("caffe_language_host_control" if host_control else "caffe_language")
    output = run / (
        "host_control_comparison.json" if host_control else "vlm_comparison.json"
    )
    if host_control:
        rows = [row for row in rows if (target / (row["id"] + ".npz")).is_file()]
        if not rows:
            raise ValueError("No complete host-control samples found")
    settings = run / "vlm_settings.json"
    settings = json.loads(settings.read_text()) if settings.is_file() else {}
    split_config = settings.get("caffe_split_config")
    source = settings.get("vision_inputs_from")
    prefill, decode, examples = [], [], []
    step_bins = [[] for _ in range(10)]
    for row in rows:
        name = row["id"]
        with (
            np.load(run / "onnx_language" / f"{name}.npz") as oa,
            np.load(target / f"{name}.npz") as ca,
        ):
            a, b, free = oa["logits"], ca["forced_logits"], ca["free_logits"]
            assert a.shape == b.shape == free.shape == (11, 151936)
            oids = a[:10].argmax(axis=1)
            cids = free[:10].argmax(axis=1)
            first = score(a[0], b[0])
            prefill.append(first)
            detail = []
            for i in range(10):
                paired = score(a[i + 1], b[i + 1])
                decode.append(paired)
                step_bins[i].append(paired)
                detail.append(dict(step=i + 1, input_token=int(oids[i]), **paired[1]))
            idx = np.flatnonzero(oids != cids)
            difference = None
            if len(idx):
                pos = int(idx[0])
                onnx_id, caffe_id = int(oids[pos]), int(cids[pos])
                # Both histories are identical up to the first differing prediction.
                difference = dict(
                    position=pos + 1,
                    onnx_id=onnx_id,
                    caffe_id=caffe_id,
                    onnx_max_logit=float(a[pos, onnx_id]),
                    onnx_max_token_ids=np.flatnonzero(
                        a[pos] == a[pos, onnx_id]
                    ).tolist(),
                    onnx_logit_advantage=float(a[pos, onnx_id] - a[pos, caffe_id]),
                    caffe_logit_advantage=float(
                        free[pos, caffe_id] - free[pos, onnx_id]
                    ),
                )
            examples.append(
                dict(
                    id=name,
                    question=row["question"],
                    prompt_tokens=row["prompt_tokens"],
                    prefill=first[1],
                    decode_same_onnx_prefix=detail,
                    onnx_generation=token_details(tok, oids, eos),
                    caffe_generation=token_details(tok, cids, eos),
                    free_token_matches=int((oids == cids).sum()),
                    free_exact=bool(not len(idx)),
                    first_difference=difference,
                    first_free_mismatch=int(idx[0] + 1) if len(idx) else None,
                    cache_and_mask_checks=json.loads(
                        (target / f"{name}.json").read_text()
                    ),
                )
            )
    n = len(rows)
    doc = dict(
        mode="diagnostic_host_causal_softmax_and_projected_v"
        if host_control
        else (split_config or "unmodified_caffe_splits"),
        method=dict(
            reference="ONNX Runtime CPU",
            candidate="Caffe CPU, qdq=0",
            images="384x384",
            vision_features=f"Each backend consumes its own saved features from {source}"
            if source
            else "Each backend consumes its own fresh vision outputs",
            prompt_split="prmpt_prc_128",
            token_split="tkn_gen_1024",
            lm_head="lmhead/split_36",
            decoding="Greedy batch=1; fixed ten emitted tokens including the prefill selection; EOS recorded, no early stop",
            decode_measurement="Ten one-token KV-cache forwards. The final forward scores the successor of emitted token 10 but does not append it.",
            aggregation="Metrics use concatenated logits, equally weighting all vocabulary entries and measured positions.",
            top5_overlap="Mean intersection size of the two sets of five highest-scoring tokens, out of five.",
        ),
        sample_count=n,
        summary=dict(
            prefill=aggregate(prefill),
            decode_same_onnx_prefix=aggregate(decode),
            free_running=dict(
                equal_tokens=sum(x["free_token_matches"] for x in examples),
                total_tokens=10 * n,
                exact_sequences=sum(x["free_exact"] for x in examples),
                total_sequences=n,
            ),
        ),
        by_decode_step=[
            dict(step=i + 1, **aggregate(v)) for i, v in enumerate(step_bins)
        ],
        samples=examples,
    )
    tmp = output.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(output)
    print(output, flush=True)
    print(json.dumps(doc["summary"], indent=2), flush=True)
    return doc


def write_summary(run):
    def read(name):
        return json.loads((run / name).read_text())

    comparison = read("vlm_comparison.json")
    agg = comparison["summary"]
    aligned = read("decode_onnx_kv_comparison.json")
    free = agg["free_running"]
    lines = [
        "# VLM 端到端精度对比",
        "",
        f"MM-Vet 前 {comparison['sample_count']} 条记录，384×384。"
        "ONNX 与 Caffe 各自使用本端的视觉特征，分别运行 36 层语言模型和 LM head。"
        "下表对所有有效位置的全词表 logits 汇总，top-1 为预测 token 相同的位置数。",
        "",
        "| 测量 | top-1 一致 | 余弦相似度 | 相对 L2 | MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, m in (
        ("Prefill 末位", agg["prefill"]),
        ("Decode，同 token 前缀，各自的 cache", agg["decode_same_onnx_prefix"]),
        ("Decode，每一步均导入 ONNX 历史 KV", aligned["summary"]),
    ):
        lines.append(
            f"| {label} | {m['top1_equal']}/{m['vectors']} | {m['cosine']:.6f} | "
            f"{m['rel_l2']:.2%} | {m['mae']:.4f} |"
        )
    lines += [
        "",
        f"自由生成的 token 逐位置一致 {free['equal_tokens']}/{free['total_tokens']}，"
        f"整段一致 {free['exact_sequences']}/{free['total_sequences']}。"
        "每端输出 10 个 token，首次 EOS 后继续记录到固定长度。第 10 次 decode 的预测仅参与 logits 对比。",
        "",
        "| 样本 | prompt tokens | Prefill top-1（ONNX / Caffe） | 10-token 匹配数 | Caffe 首次 EOS 位置 |",
        "|---|---:|---|---:|---:|",
    ]
    for row in comparison["samples"]:
        first = row["prefill"]
        eos = row["caffe_generation"]["first_eos_position"]
        lines.append(
            f"| {row['id']} | {row['prompt_tokens']} | {first['onnx_top1']} / {first['caffe_top1']} | "
            f"{row['free_token_matches']}/10 | {eos or '—'} |"
        )
    lines += [
        "",
        "## 各样本自由生成的 token ID",
        "",
        "| 样本 | ONNX | Caffe | 首个分歧位置（从 1 起） |",
        "|---|---|---|---:|",
    ]
    for row in comparison["samples"]:
        onnx_ids = " ".join(map(str, row["onnx_generation"]["ids"]))
        caffe_ids = " ".join(map(str, row["caffe_generation"]["ids"]))
        lines.append(
            f"| {row['id']} | {onnx_ids} | {caffe_ids} | {row['first_free_mismatch'] or '—'} |"
        )
    differences = [r for r in comparison["samples"] if r.get("first_difference")]
    if differences:
        aligned_by_id = {r["id"]: r["steps"] for r in aligned["samples"]}
        lines += [
            "",
            "## 首个分歧位置的 logits",
            "",
            "下表取两端生成历史仍相同的那个位置。分差为本端所选 token 与另一候选 token 的 logit 差。",
            "",
            "| 样本 | 位置 | ONNX 选择 | Caffe 选择 | ONNX 分差 | Caffe 分差 | 换入 ONNX 历史 KV 后 Caffe 选择 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        tie_notes = []
        for row in differences:
            d = row["first_difference"]
            pos = d["position"]
            restored = (
                aligned_by_id[row["id"]][pos - 2]["caffe_top1"] if pos > 1 else "—"
            )
            lines.append(
                f"| {row['id']} | {pos} | {d['onnx_id']} | {d['caffe_id']} | "
                f"{d['onnx_logit_advantage']:.5f} | {d['caffe_logit_advantage']:.5f} | {restored} |"
            )
            ties = d.get("onnx_max_token_ids", [])
            if d["caffe_id"] in ties and len(ties) > 1:
                tie_ids = "、".join(map(str, ties))
                # Keep the Markdown table contiguous; add tie details below it.
                row_note = f"{row['id']} 的 ONNX 最高 logit 为 {d['onnx_max_logit']:g}，token {tie_ids} 并列。"
                tie_notes.append(row_note)
        if tie_notes:
            lines.extend(["", *tie_notes])
    if (run / "split_boundaries.json").is_file():
        boundaries = read("split_boundaries.json")
        probes = [r["cache_and_mask_checks"] for r in comparison["samples"]]
        cross_rows = [
            row
            for p in probes
            for chunk in p["prefill"]
            if chunk["start"] > 0
            for row in chunk["rows"]
        ]
        lines += [
            "",
            "## 分片边界复核",
            "",
            f"在这 {len(probes)} 条样本的第 0 层，跨块首尾有效行的 softmax 对合法 key "
            f"的最大绝对误差为 {max(row['causal_softmax_max_abs'] for row in cross_rows):.3g}。"
            if cross_rows
            else "本次请求未跨越 prefill 块。",
            f"首次 decode 写入的 V 与投影的最大绝对差为 "
            f"{max(p['decode']['v_slot_max_abs_vs_projection'] for p in probes):.3g}，"
            f"同组其他行的最大改变量为 "
            f"{max(p['decode']['v_other_rows_max_abs_change'] for p in probes):.3g}。",
            "独立分片测试还核对了末块补齐、上下文末尾以及 V cache 跨组写入位置 "
            + "、".join(str(d["v_slot"]) for d in boundaries["decode"])
            + "。[边界测试结果](split_boundaries.json)",
        ]
    if (run / "host_control_comparison.json").is_file():
        control = read("host_control_comparison.json")["summary"]
        lines += [
            "",
            "## 首条样本的主机端对照",
            "",
            f"对齐跨块 causal softmax 和当前 V 的回写后，prefill logits 余弦为 "
            f"{control['prefill']['cosine']:.6f}，相同前缀下 decode logits 余弦为 "
            f"{control['decode_same_onnx_prefix']['cosine']:.6f}，"
            f"自由生成 token 一致 {control['free_running']['equal_tokens']}/10。",
        ]
        if (run / "decode_v_write_control.json").is_file():
            v = read("decode_v_write_control.json")["summary"]
            lines += [
                "",
                f"逐步提供 ONNX 历史 KV 且只对齐当前 V 写入时，decode top-1 一致 "
                f"{v['top1_equal']}/{v['vectors']}，logits 余弦为 {v['cosine']:.6f}。",
            ]
    lines += [
        "",
        "每个样本的两端 token ID、文本、逐步指标、注意力及 KV 探针见 "
        "[vlm_comparison.json](vlm_comparison.json)。"
        "逐步对齐历史的结果见 [decode_onnx_kv_comparison.json](decode_onnx_kv_comparison.json)。",
    ]
    (run / "vlm_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--host-control", action="store_true")
    p.add_argument(
        "--summary",
        action="store_true",
        help="Write the Markdown report from completed comparisons",
    )
    args = p.parse_args()
    if args.summary:
        write_summary(args.run.resolve())
    else:
        report(args.run.resolve(), args.host_control)

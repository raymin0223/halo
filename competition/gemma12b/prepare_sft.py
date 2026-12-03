"""Prepare a four-domain, single-assistant-target pilot with embedded screenshots."""

# ruff: noqa: T201
# CLI output.

import gzip
import hashlib
import io
import json
import re
import struct
from collections import Counter

import datasets
from fetch import SOURCES, directory
from panel import OUT, digest, lines, normalized, ordered, parquet, rank, read_lines
from PIL import Image
from tfrecord import example_pb2
from transformers import AutoProcessor

# Per-source train / development quotas. Development parents never enter SFT.
QUOTAS = {
    "swe_smith": (28, 3),
    "swe_gym": (4, 1),
    "airline": (11, 2),
    "retail": (11, 1),
    "telecom": (10, 1),
    "seeker": (26, 4),
    "toolace": (22, 2),
    "android": (16, 2),
}
CAP = 8192


def message(role, content):
    return {"role": role, "content": content}


def example(source, group, context, target, evidence, *, system=None, image=None, row_id=None):
    messages = [] if not system else [message("system", system)]
    messages.extend([message("user", context), target if isinstance(target, dict) else message("assistant", target)])
    return {
        "source": source,
        "group": digest(normalized(group)),
        "source_id": str(group if row_id is None else row_id),
        "messages": messages,
        "image": image,
        "evidence": evidence,
    }


def transcript(turns):
    # Earlier agent steps are part of the observation. Only the new assistant step receives labels.
    return "\n\n".join(f"{role}: {text}" for role, text in turns)


def software(source):
    for r in parquet(source, "train.success.oss" if source == "swe_gym" else "train"):
        if source == "swe_smith" and not r["resolved"]:
            continue
        turns = r["messages"]
        issue = next((m["content"] for m in turns if m["role"] == "user"), "")
        match = re.search(r"<pr_description>(.*?)</pr_description>", issue, re.S | re.I)
        group = match.group(1).strip() if match else issue.strip()
        if not group:
            continue
        # The first complete assistant action starts from the original problem and avoids a truncated trace.
        index = next((i for i, m in enumerate(turns) if m["role"] == "assistant" and i > 0), None)
        if index is None or not turns[index]["content"].strip():
            continue
        yield (
            source,
            example(
                source,
                group,
                issue,
                turns[index]["content"],
                "resolved_trajectory_first_action",
                system=turns[0]["content"] if turns[0]["role"] == "system" else None,
                row_id=r.get("traj_id") or digest(normalized(group)),
            ),
        )


def support():
    with (directory("tau_sft") / "tau2_sft_train.jsonl").open() as file:
        seen = set()
        for line in file:
            r = json.loads(line)
            meta, answer = r["metadata"], r["answer"]
            dialog = str(meta["source_dialog_id"])
            domain = "telecom" if dialog.isdigit() and "task_id" in meta else dialog.split("_")[0]
            parent = (
                meta.get("scenario_id")
                or meta.get("reason_for_call")
                or str(meta.get("task_id", dialog)).split("[PERSONA:")[0]
            )
            group = domain + "/" + parent
            if domain not in {"airline", "retail", "telecom"} or group in seen or meta["correct"] != 1:
                continue
            target = message("assistant", answer.get("content") or "")
            if answer.get("thinking"):
                target["reasoning"] = answer["thinking"].strip()
            if answer.get("tool_calls"):
                calls = []
                for call in answer["tool_calls"]:
                    fn = call.get("function", call)
                    if not fn.get("name"):
                        break
                    arguments = fn.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except ValueError:
                            break
                    if not isinstance(arguments, dict):
                        break
                    calls.append({"type": "function", "function": {"name": fn["name"], "arguments": arguments}})
                if len(calls) != len(answer["tool_calls"]):
                    continue
                target["tool_calls"] = calls
            if not (target["content"] or target.get("tool_calls")):
                continue
            turns = r["messages"]
            history = []
            for m in turns[1:]:
                text = m.get("content") or ""
                if m.get("tool_calls"):
                    text += "\n" + json.dumps(m["tool_calls"], ensure_ascii=False, sort_keys=True)
                history.append((m.get("name", m["role"]) if m["role"] == "tool" else m["role"], text))
            if sum(len(t) for _, t in history) + len(turns[0]["content"]) > 28000:
                continue
            seen.add(group)
            yield (
                domain,
                example(
                    "tau_sft",
                    group,
                    transcript(history),
                    target,
                    "upstream_correct_label",
                    system=turns[0]["content"],
                    row_id=f"{meta['source_dialog_id']}/{meta['turn_index']}",
                ),
            )


def research():
    for r in json.loads((directory("seeker") / "0.8k_train_data.json").read_text()):
        if not (r["metric"]["is_valid_answer"] and r["metric"]["em"] == 1):
            continue
        evidence = [
            s["doc_gen"].replace("<|begin_search_result|>", "").replace("<|end_search_result|>", "").strip()
            for s in r["output"]
            if s.get("doc_gen")
        ]
        if not evidence or not isinstance(r["answer"], str) or not r["answer"].strip():
            continue
        prompt = r["question"] + "\n\nSearch results:\n" + "\n\n".join(evidence)
        yield (
            "seeker",
            example("seeker", r["question"], prompt, r["answer"], "reference_matched_grounded_answer", row_id=r["id"]),
        )


def app_tools():
    for i, r in enumerate(json.loads((directory("toolace") / "data.json").read_text())):
        turns = r["conversations"]
        # Train a user-facing answer grounded in a completed tool call and its result.
        for j in range(2, len(turns)):
            prev, current = turns[j - 1], turns[j]
            if prev["from"] != "tool" or current["from"] != "assistant" or current["value"].lstrip().startswith("["):
                continue
            try:
                result = json.loads(prev["value"])
            except ValueError:
                continue
            if (
                not isinstance(result, list)
                or not result
                or not all(isinstance(x, dict) and "results" in x for x in result)
            ):
                continue
            yield (
                "toolace",
                example(
                    "toolace",
                    turns[0]["value"],
                    transcript([(m["from"], m["value"]) for m in turns[:j]]),
                    current["value"],
                    "upstream_tool_result",
                    system=r["system"],
                    row_id=i,
                ),
            )
            break


def android():
    folder = directory("android")
    split_bytes = (folder / "splits.json").read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != "aa0943b0b4eb354796f3daf4a6e36836918c71254db2d4060b45ae98213ad2b6":
        raise ValueError("AndroidControl split checksum mismatch")
    train = set(json.loads(split_bytes)["train"])
    with gzip.open(folder / "android_control-00000-of-00020", "rb") as stream:
        while header := stream.read(12):
            size = struct.unpack("<QI", header)[0]
            fields = example_pb2.Example.FromString(stream.read(size)).features.feature
            if len(stream.read(4)) != 4:
                raise ValueError("Incomplete TFRecord")
            episode = fields["episode_id"].int64_list.value[0]
            if episode not in train:
                continue
            goal = fields["goal"].bytes_list.value[0].decode()
            actions = [json.loads(a) for a in fields["actions"].bytes_list.value]
            candidates = [
                i for i, a in enumerate(actions) if i > 0 and a["action_type"] in {"click", "long_press", "scroll"}
            ]
            if not candidates:
                continue
            step = ordered(candidates, lambda i, episode=episode: f"{episode}/{i}")[0]
            image = fields["screenshots"].bytes_list.value[step]
            with Image.open(io.BytesIO(image)) as screenshot:
                width, height = screenshot.size
            context = (
                f"Goal: {goal}\nPrevious actions: {json.dumps(actions[:step])}\n"
                f"Choose the next Android action as JSON. Coordinates are pixels on a {width} by {height} screen."
            )
            yield (
                "android",
                example(
                    "android",
                    goal,
                    context,
                    json.dumps(actions[step], sort_keys=True),
                    "human_demo",
                    image=image,
                    row_id=f"{episode}/{step}",
                ),
            )


def build():
    processor = AutoProcessor.from_pretrained(directory("model"), local_files_only=True)
    # Keep a bounded, deterministically ranked pool per stratum, including alternatives for overlength rows.
    pools = {k: {} for k in QUOTAS}
    for stream in (software("swe_smith"), software("swe_gym"), support(), research(), app_tools(), android()):
        for key, r in stream:
            pool = pools[key]
            group = r["group"]
            if group in pool:
                continue
            limit = 4 * sum(QUOTAS[key])
            if len(pool) >= limit:
                worst = max(pool, key=rank)
                if rank(group) >= rank(worst):
                    continue
                del pool[worst]
            pool[group] = r

    blocked = {r["group"] for r in read_lines(OUT / "panel.jsonl")}
    eval_stems = {normalized(r["problem"]) for r in parquet("aime", "train")}
    eval_stems.update(normalized(r["question"]) for r in parquet("mmlu", "test"))
    eval_stems.update(normalized(r["problem_statement"]) for r in parquet("swe_verified", "test"))
    splits, audit = {"train": [], "test": []}, []
    for key, (n_train, n_test) in QUOTAS.items():
        count = 0
        for r in ordered(pools[key].values(), lambda r: r["group"]):
            group, image = r["group"], r["image"]
            ih = hashlib.sha256(image).hexdigest() if image else None
            if group in blocked or (ih and ih in blocked):
                continue
            corpus = normalized("\n".join(m.get("content") or "" for m in r["messages"]))
            if any(stem in corpus for stem in eval_stems if len(stem) >= 40):
                continue
            chat = r["messages"]
            render_chat = [dict(m) for m in chat]
            images = []
            if image:
                images = [Image.open(io.BytesIO(image)).convert("RGB")]
                render_chat[0]["content"] = [{"type": "image"}, {"type": "text", "text": chat[0]["content"]}]
            text = processor.apply_chat_template(render_chat, tokenize=False)
            # A literal marker inside a user transcript would silently supervise the wrong span.
            if text.count("<|turn>model\n") != 1:
                continue
            ids = processor(text=text, images=images or None, add_special_tokens=False)["input_ids"][0]
            if len(ids) > CAP or not text.partition("<|turn>model\n")[2].strip():
                continue
            split = "test" if count < n_test else "train"
            blocked.add(group)
            if ih:
                blocked.add(ih)
            serialized = json.dumps(chat, ensure_ascii=False)
            splits[split].append(
                {"messages": serialized, "images": [{"bytes": image, "path": None}] if image else [], "group": group}
            )
            audit.append(
                {
                    "source": r["source"],
                    "revision": SOURCES[r["source"]]["revision"],
                    "stratum": key,
                    "source_id": r["source_id"],
                    "group": group,
                    "split": split,
                    "evidence": r["evidence"],
                    "image_sha256": ih,
                    "content_sha256": digest(serialized),
                    "tokens": len(ids),
                }
            )
            count += 1
            if count == n_train + n_test:
                break
        if count != n_train + n_test:
            raise ValueError(f"{key}: found only {count} eligible groups, need {n_train + n_test}")
    features = datasets.Features(
        {"messages": datasets.Value("string"), "images": [datasets.Image()], "group": datasets.Value("string")}
    )
    data = datasets.DatasetDict(
        {
            s: datasets.Dataset.from_list(ordered(rows, lambda r: r["group"]), features=features)
            for s, rows in splits.items()
        }
    )
    data.save_to_disk(str(OUT / "sft"))
    (OUT / "sft-provenance.jsonl").write_text(lines(audit))
    print(
        f"Prepared {dict(Counter(r['split'] for r in audit))}; longest row: {max(r['tokens'] for r in audit)} tokens."
    )


if __name__ == "__main__":
    build()

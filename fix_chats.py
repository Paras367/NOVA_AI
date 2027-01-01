
import json
import os
import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

FILES = [
    "extra_chats.jsonl",
    "auto_chats.jsonl",
]


def convert(data):
    if not isinstance(data, dict):
        return None

    # Already in the expected format
    if isinstance(data.get("messages"), list):
        messages = data["messages"]

        if len(messages) >= 2:
            return {"messages": messages}

        return None

    # Convert flat format to nested messages format
    question = data.get("message") or data.get("user_message")
    answer = data.get("assistant_message") or data.get("response")

    if not isinstance(question, str) or not isinstance(answer, str):
        return None

    question = question.strip()
    answer = answer.strip()

    if not question or not answer:
        return None

    return {
        "messages": [
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]
    }


def process(filename):
    source = DATA_DIR / filename
    temp = source.with_name(source.name + ".tmp")
    backup = source.with_name(source.name + ".flat.bak")

    if not source.exists() or source.stat().st_size == 0:
        print(f"[SKIP] Missing or empty: {filename}")
        return

    print(f"\nProcessing: {filename}")

    records = []
    invalid = 0
    duplicates = 0
    seen = set()

    try:
        with source.open("r", encoding="utf-8-sig") as infile:
            for line_number, line in enumerate(infile, 1):
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                    record = convert(data)

                    if record is None:
                        invalid += 1
                        print(f"[INVALID] Line {line_number}")
                        continue

                    messages = record["messages"]

                    # Deduplicate complete conversations
                    key = json.dumps(
                        messages,
                        sort_keys=True,
                        ensure_ascii=False
                    )

                    if key in seen:
                        duplicates += 1
                        continue

                    seen.add(key)
                    records.append(record)

                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    invalid += 1
                    print(f"[ERROR] Line {line_number}: {error}")

        if not records:
            print("[STOPPED] No valid conversations. Original preserved.")
            return

        # Write temporary JSONL
        with temp.open("w", encoding="utf-8", newline="\n") as outfile:
            for record in records:
                outfile.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

            outfile.flush()
            os.fsync(outfile.fileno())

        # Verify output before replacing original
        with temp.open("r", encoding="utf-8") as infile:
            verified = [json.loads(line) for line in infile]

        if len(verified) != len(records):
            raise ValueError("Verification failed: record count mismatch")

        for record in verified:
            if not isinstance(record.get("messages"), list):
                raise ValueError("Invalid output schema")

        # Preserve current flat-format files
        if not backup.exists():
            shutil.copy2(source, backup)

        # Replace original only after verification
        os.replace(temp, source)

        print(f"[SUCCESS] {filename}")
        print(f"Valid conversations: {len(records)}")
        print(f"Invalid records: {invalid}")
        print(f"Duplicates: {duplicates}")
        print(f"Output size: {source.stat().st_size} bytes")

    except Exception as error:
        if temp.exists():
            temp.unlink()

        print(f"[FAILED] {filename}: {error}")
        print("[SAFE] Original was not intentionally replaced.")


def main():
    print("=" * 50)
    print("       NOVA DATASET SCHEMA CONVERTER")
    print("=" * 50)
    print(f"Directory: {DATA_DIR}")

    for filename in FILES:
        process(filename)

    print("\nConversion completed.")


if __name__ == "__main__":
    main()
